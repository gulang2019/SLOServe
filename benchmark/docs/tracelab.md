# TraceLab coding-agent workload: findings and decisions

Loader: `benchmark/tracelab.py` (`load_tracelab`). Tests: `tests/test_benchmark_tracelab.py`.
Source: TraceLab release `v0.0.1`, `assets/datasets/tracelab/syfi_coding_trace.jsonl.gz`
(sha256 `9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b`), 357,161 rounds,
of which Codex 216,823 rounds / 1,589 sessions and Claude 140,338 rounds / 2,676 sessions.
Each row is one LLM round with token counts, `timing_events[]` and `tools[]`; there are no
token ids or block hashes.

## Target and setup decisions

| Decision | Choice | Why |
|---|---|---|
| Metric | Mean and P99 **turn latency** (`main.turn_stats`): first call's arrival (the user message) → last call's finish before the next user message, so recorded tool waits inside the turn count; per-call latency is secondary | What the human sees is the wait for the agent to finish a turn |
| Load | Closed loop: N concurrent segments; `Request.next_req = (gap_s, next)` releases the next round `gap_s` after the previous one finishes | Concurrency sets memory pressure directly |
| Provider | Codex first; Claude needs its own reconstruction rule (below) | |
| Sub-agents | Chains only | Each session is a chain; sub-agents are separate, unlinked sessions (see "Dependencies and sub-agents") |
| Model / parallelism / hardware | Must be tunable and produce both the performance model and the KV memory size | Setup not fixed yet |

## Findings

### Human waits (last model output → next `user_message`)

| | n | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|---|---|
| Codex | 17,013 | 9 s | 33 s | 2.4 min | 9.2 min | 30 min | 1.4 h | 18.8 h |
| Claude | 16,878 | 9 s | 36 s | 2.1 min | 5.0 min | 24 min | 1.0 h | 13.8 h |

Codex tool gaps (last model output → last tool result of the next round): p50 1.2 s,
p75 7.3 s, p90 28 s, p99 226 s. Codex user turns per session: p50 3, p90 27, p99 157.

**Decision:** split conversations at human waits > `split_wait_s` (default 300 s); shorter
waits are replayed as recorded. Codex segments by threshold:

| split_wait_s | segments | rounds/segment p25/p50/p90 | first prompt of segment p50/p90 |
|---|---|---|---|
| 60 | 12,752 | 2 / 7 / 38 | 115k / 204k |
| 300 | 7,684 | 4 / 13 / 58 | 107k / 204k |
| 1800 | 3,299 | 8 / 23 / 147 | 30k / 184k |
| 3600 | 2,637 | 10 / 27 / 192 | 22k / 177k |

### Reasoning tokens

Codex `reasoning_output_tokens` is part of `output_tokens` (99.999% of rows; median 25%).
Test: Δ = input(i+1) − input(i) against output(i).

- **Codex keeps reasoning within a turn**: next round starts with a tool result → Δ < output in 1.1% of pairs.
- **Codex drops all reasoning of the previous turn at a user message**: 48% of user turns
  shrink, 90% of those mildly (0.90–1.00×). On non-shrinking user turns, "drop only the last
  round's reasoning" is contradicted (residual < −50 tokens, user message ≈ chars/4) in 33%;
  "drop the whole previous turn's reasoning" in 13%, median residual +67 tokens. This matches
  the Responses API, which passes reasoning items back during a tool loop and drops them from
  earlier turns.
- **Claude keeps its full output** (thinking included, no separate count): Δ < output in 1%
  both within turns and at user turns; 1.7% of user turns shrink.

Consequence for KV reuse: reasoning items are interleaved with the turn, so at a Codex user
turn the prefix breaks at the first reasoning item of the previous turn. The whole previous
turn (tool calls, results, final answer) is recomputed at the next user turn.

### Compaction and sub-agents (Codex)

- No consecutive rounds overlap in time in any Codex session.
- 1,387 large shrinks (< 0.5×) in 331 sessions, 85% mid-turn, at a pre-shrink context of
  p10/p50/p90 185k/226k/242k tokens (near the context window). Of 1,102 that later regrow to
  ≥ 0.9× the old size, 1,046 regrow gradually (median 83 rounds) and 56 jump back in one step.
  So large shrinks are compaction, and each session is a chain.

### Dependencies and sub-agents (both providers)

What the schema links explicitly, within a session only:
- `session_id` + `round_index`: call order (the chain).
- `tool_call_id`: a `tool_call` in one round's `timing_events`/`tools[]` to its `tool_result`
  event in a later round; `tools[]` also has `emitted_at` / `result_at`.
- `turn_id` (Codex only) groups rounds into user turns; `user_message` events mark human turns.

Not tracked: any link between sessions. Sub-agents are separate sessions in both providers.
The Codex extractor reads the child's `parent_thread_id` but only uses it to route replayed
parent history back to the parent session; it is not written out. The Claude extractor keys
sessions by transcript path, and sanitization pseudonymizes every id to a UUID, so the path
structure linking a sub-agent to its parent is lost. Links can only be inferred from timing
plus tool names (Claude `Task`/`Agent`; Codex `spawn_agent`/`wait_agent`/`close_agent`),
matched by `project` (Claude) or `user` (Codex rows have no `project`).

| | Parents (launch sub-agents) | Child-like sessions (span inside a parent's launch window) | No sub-agents |
|---|---|---|---|
| Codex | 12 sessions (0.8%), 13.5% of rounds, 230 spawns | 203 (12.8%), 4.1% of rounds | 82.4% of rounds |
| Claude | 276 sessions (10.3%), 49.2% of rounds, 1,161 launches | 627 (23.4%), 6.9% of rounds | 43.9% of rounds |

The child count is a heuristic (an unrelated concurrent session inside a long launch window
counts as a child; 375 of 1,156 Claude launch windows contain no child). Consequence for the
chain replay: a parent's wait on its sub-agent is replayed as a recorded tool wait (which
already contains the sub-agent's real run), while child sessions also run as independent
segments, so child load (about 4% of Codex rounds) is counted twice and the parent's wait does
not depend on the simulated sub-agent speed.
- 12 rows have zero input/output (dropped); 144 rows have no output timestamps (gap 0); 5,014
  rows have no input event (`first_input_event_type = None`, gap 0, same turn).

## Reconstruction rules (Codex), as implemented

Per segment, spans are `(span_id, n_tokens)`; block hashes are chained over spans
(`block_hashes`), so equal prefixes hash equal and a removed span changes every later hash.

1. First round of a segment: one fresh span of `input_tokens` (cold start; no reuse across segments).
2. After each round, append output spans: reasoning first, then visible output.
3. Next round with a `user_message`: remove the previous turn's reasoning spans.
4. Then compare the carried context with the recorded input:
   - input < `compaction_ratio` (0.5) × carried → compaction: replace with one fresh span;
   - input < carried → truncate the carried context to the input length (2,514 cases, about 1.2% of rounds);
   - input > carried → append one new span for the difference.
5. Gaps: tool round → last tool result − previous last output; user round → user message −
   previous last output (split if > `split_wait_s`); missing timestamps → 0.

Full trace: 7,684 segments, 216,811 requests, 6,095 splits, 1,326 compactions, 2,514
truncations, loads in about 5 s and about 200 MB. On the first 40k requests every rebuilt
prompt length equals the recorded input, and the structural prefix hit against the previous
round is 98%.

## Simulator modelling assumptions (benchmark/memory.py, policies.py, main.py)

- **GPU prefix cache** is keyed by chained block hashes (vLLM v1 style): a block is published
  once full and computed, freed blocks keep their hash in an LRU queue (tail blocks freed
  first), and eviction drops the hash. Concurrent requests share published blocks.
- **CPU tier is infinite and write-through**: every published block is also in host memory.
  GPU→CPU copies are free and instant. A CPU-only hit costs a CPU→GPU transfer on a FIFO link
  (`c2g_bandwidth`); the request waits for it before reaching the scheduler. So preemption
  rarely recomputes: the victim's KV comes back as a load.
- **Admission allocates the whole (resume) prompt**; decode grows one block at a time in
  `allocate`. The prefix hit is capped to leave the last prompt token to compute.
- **Preemption** frees the victim's blocks (they stay cached until evicted) and resubmits it
  later with `RequestInstance.as_request()` (prompt + delivered outputs); progress is
  re-derived from the prefix hit at re-admission.
- **Scheduler contract**: a completion must be a subset of the proposal with identical token
  counts; dropped proposals go to `_on_dropped`. Only `GreedyScheduler` supports preemption
  and dropping; the SLO adaptors raise `NotImplementedError` if memory ever binds for them.
- **Performance model**: `Qwen/Qwen2.5-7B-Instruct@A100-80GB`, measured up to 1M context
  (benchmark/profiling/README.md); the KV pool is the profiled SGLang pool, 1,078,045 tokens (61.8 GB).
  `mem_sweep` uses one KV size and varies N. Under this model decode is 81% (Codex) / 86% (Claude v0)
  of solo GPU time and is KV-bandwidth bound (each output token reads its whole context), so the GPU
  saturates at about the N where the pool fills (FCFS: pool 87–90% held at N = 16; unlimited-KV turn
  latency already +45% from N = 8 to 16). Unlimited-KV runs read more KV per step than fits in the pool,
  so they are a reference, not an achievable configuration.
- Block size 64 in trace runs (matches hash cost; 16 makes hashing about 4× slower).

## Claude v0 (`load_tracelab(provider='claude')`)

Only sessions with no sub-agent involvement and no compaction; both filters are mandatory for
Claude (sub-agent links and the compaction rule are not implemented). With them, every session is
an append-only chain under the existing rules: Claude keeps thinking in context (verified: at user
turns, calls that thought carry their whole output exactly like calls that did not), and it records
no separate reasoning count, so the Codex reasoning-drop rule never fires.

- Kept: 1,723 of 2,676 sessions → 2,577 segments, 49,794 of 140,338 calls (35.5%). Dropped: 903
  sessions for sub-agents (parents + child-like), 50 for compaction (90,540 calls); 338 small
  shrinks handled as truncation. Every rebuilt prompt length equals the recorded input.
- Biased sample: sub-agent parents are the long sessions (49% of calls), so v0 keeps the shorter,
  smaller ones: context + output p50/p90/p99/max 92k/277k/596k/831k (all Claude: 134k/484k/923k/1.0M).
- The largest kept call needs about 48 GB of KV at 57,344 bytes per token, so KV must be at least
  about 50 GB; 160 GB with 8 concurrent agents shows no memory pressure (0 preemptions).
- Codex can use the same filters (`exclude_subagents=True, exclude_compaction=True`), off by default.

## Open concerns

- **Shared system prompt across sessions is not modeled.** Every segment starts with one fresh
  span, so the Codex system and tool preamble is never shared between concurrent segments.
  This makes the prefix cache pessimistic.
- **Segment starts are always cold.** Splitting gives up KV reuse across long human waits,
  including reuse that a CPU-tier cache could have provided. A policy study of host offload
  needs segments that keep their predecessor's hashes and run in order.
- **The user-message token estimate (chars / 4) is crude.** It explains about 13% of user turns
  that contradict the reasoning-drop rule; truncation absorbs those.
- **`block_hashes` is O(context) per request** (about 1 ms per 100k tokens). It should be cached
  or computed incrementally per segment before full-trace simulation.
- **Context length.** Codex prompts reach about 240k tokens (p99); `ModelSpec.max_context`
  filtering (`max_context=`) drops segments silently into `LoadReport.dropped_segments_context`.
  Report that count with results.
- **Placeholder `ttft`/`tpot`** (1e9) satisfy the scheduler contract only. Replace them once the
  contract carries an end-to-end SLO.
- **Claude reconstruction is not implemented**: append-only including thinking, plus
  compaction; Claude sub-agents appear as separate sessions and need a chains check.
- **Not yet validated against `prefix_tokens`:** at Codex user turns, the recorded cache read
  (from OpenAI's cache) should not exceed the context length at the start of the previous turn.
