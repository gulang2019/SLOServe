"""Load TraceLab coding-agent traces as closed-loop request chains.

Each conversation is split into segments at long human waits. A segment is a
chain of Requests linked by ``Request.next_req = (gap_s, next_request)``; the
loader returns the head of every segment. Prompt structure is not recorded in
the trace, so it is rebuilt from token counts (see benchmark/docs/tracelab.md):

* within a turn the context is append-only (prompt_i = prompt_{i-1} + output_{i-1} + new);
* Codex drops every reasoning item of the previous turn when a user message
  starts a new turn, which breaks the prefix at the first dropped item;
* a drop below ``compaction_ratio`` of the carried context is a compaction and
  starts a fresh context.

Spans are ``(span_id, n_tokens)``; ``block_hashes`` turns a span list into
chained per-block hashes, so equal prefixes give equal hashes and a removed
reasoning item changes every hash after it.
"""

import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .struct import Request

DEFAULT_PATH = Path(__file__).resolve().parents[1] / 'assets/datasets/tracelab/syfi_coding_trace.jsonl.gz'
_OUTPUT_EVENTS = {'reasoning', 'text', 'tool_call'}

Span = tuple[tuple[int, int], int]  # ((segment_uid, local_id), n_tokens)


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


@dataclass
class Round:
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    kind: str | None          # first input event: 'user_message', 'tool_result' or None
    input_ready: float | None  # user_message time, or last tool_result time
    last_output: float | None


@dataclass
class LoadReport:
    sessions: int = 0
    segments: int = 0
    requests: int = 0
    dropped_rows: int = 0             # input or output missing / zero
    dropped_segments_context: int = 0  # max context above max_context
    splits: int = 0                   # human waits above split_wait_s
    compactions: int = 0
    truncations: int = 0              # carried context longer than the next prompt
    sessions_dropped_subagents: int = 0   # parents or child-like sessions (exclude_subagents)
    sessions_dropped_compaction: int = 0  # any input drop below compaction_ratio (exclude_compaction)
    rounds_dropped_sessions: int = 0      # rounds in sessions dropped by the two filters
    sessions_dropped_model: int = 0       # Copilot: sessions using any other model (copilot.py)


class Segment:
    """Rebuilds per-round prompt and output spans; sequential access is O(1) amortized."""

    def __init__(self, uid: int, rounds: list[Round], compaction_ratio: float):
        self.uid, self.rounds, self.compaction_ratio = uid, rounds, compaction_ratio
        self.compactions = self.truncations = 0
        self._reset()
        # One pass to count anomalies and validate; spans are rebuilt lazily later.
        for i in range(len(rounds)):
            self.spans(i)
        self.compactions, self.truncations = self._compactions, self._truncations
        self._reset()

    def _reset(self):
        self._next_round = 0
        self._ctx: list[Span] = []
        self._turn_reasoning: set = set()
        self._next_id = 0
        self._last = None
        self._compactions = self._truncations = 0

    def _span(self, n: int) -> Span:
        self._next_id += 1
        return ((self.uid, self._next_id), n)

    def spans(self, i: int) -> tuple[list[Span], list[Span]]:
        """(prompt spans, output spans) of round i."""
        if not 0 <= i < len(self.rounds):
            raise IndexError(i)
        if self._last is not None and self._last[0] == i:
            return self._last[1], self._last[2]
        if i < self._next_round:  # rewind: rebuild from the start
            self._reset()
        while self._next_round <= i:
            prompt, output = self._advance(self.rounds[self._next_round])
            self._last = (self._next_round, prompt, output)
            self._next_round += 1
        return self._last[1], self._last[2]

    def _advance(self, r: Round):
        if not self._ctx:
            self._ctx = [self._span(r.input_tokens)]
        else:
            if r.kind == 'user_message':
                self._ctx = [s for s in self._ctx if s[0] not in self._turn_reasoning]
                self._turn_reasoning = set()
            carried = sum(n for _, n in self._ctx)
            if r.input_tokens < self.compaction_ratio * carried:
                self._ctx = [self._span(r.input_tokens)]
                self._compactions += 1
            elif r.input_tokens < carried:
                kept, total = [], 0
                for sid, n in self._ctx:
                    take = min(n, r.input_tokens - total)
                    if take <= 0:
                        break
                    kept.append((sid, take))
                    total += take
                self._ctx = kept
                self._truncations += 1
            elif r.input_tokens > carried:
                self._ctx.append(self._span(r.input_tokens - carried))
        prompt = list(self._ctx)
        output = []
        if r.reasoning_tokens:
            span = self._span(r.reasoning_tokens)
            self._turn_reasoning.add(span[0])
            output.append(span)
        if r.output_tokens - r.reasoning_tokens > 0:
            output.append(self._span(r.output_tokens - r.reasoning_tokens))
        self._ctx.extend(output)
        return prompt, output


def block_hashes(spans: list[Span], block_size: int) -> list[int]:
    """Chained hash of every full block covered by spans."""
    hashes, pieces, filled, parent = [], [], 0, 0
    for sid, n in spans:
        offset = 0
        while offset < n:
            take = min(n - offset, block_size - filled)
            pieces.append((sid, offset, offset + take))
            offset += take
            filled += take
            if filled == block_size:
                parent = hash((parent, tuple(pieces)))
                hashes.append(parent)
                pieces, filled = [], 0
    return hashes


# Tools that start a sub-agent, and (Codex) tools that wait for or close one.
_LAUNCH_TOOLS = {'claude': {'Task', 'Agent'}, 'codex': {'spawn_agent'}}
_JOIN_TOOLS = {'claude': set(), 'codex': {'wait_agent', 'close_agent'}}


@dataclass
class _SessionMeta:
    group: str | None = None                     # project (Claude) or user (Codex)
    first: float = math.inf                      # earliest event
    last: float = -math.inf                      # latest event
    launches: list = field(default_factory=list)  # [(start, end)] launch windows
    joins: list = field(default_factory=list)     # Codex wait/close result times

    def windows(self, provider: str):
        if provider == 'claude':
            return self.launches
        if not self.launches:  # Codex: the child may run until the parent's last wait/close
            return []
        return [(min(a for a, _ in self.launches), max(self.joins + [self.last]))]


def _subagent_sessions(meta: dict[str, _SessionMeta], provider: str) -> set[str]:
    """Parents (launch a sub-agent) plus sessions running inside another session's launch window.

    Inferred from timing (the trace has no parent link): see benchmark/docs/tracelab.md.
    """
    parents = {sid for sid, m in meta.items() if m.launches}
    windows = defaultdict(list)
    for sid in parents:
        for a, b in meta[sid].windows(provider):
            windows[meta[sid].group].append((a, b, sid))
    children = {sid for sid, m in meta.items() if sid not in parents and any(
        p != sid and a - 1 <= m.first and m.last <= b + 1 for a, b, p in windows[m.group])}
    return parents | children


def _read_rounds(path: Path, provider: str):
    sessions: dict[str, list[tuple[int, Round]]] = defaultdict(list)
    meta: dict[str, _SessionMeta] = defaultdict(_SessionMeta)
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['provider'] != provider:
                continue
            m = meta[row['session_id']]
            m.group = row.get('project') if provider == 'claude' else row.get('user')
            events = row.get('timing_events') or []
            for e in events:
                t = _ts(e['timestamp'])
                m.first, m.last = min(m.first, t), max(m.last, t)
            for tool in row.get('tools') or []:
                if tool['tool_name'] in _LAUNCH_TOOLS[provider] and tool.get('emitted_at'):
                    start = _ts(tool['emitted_at'])
                    m.launches.append((start, _ts(tool['result_at']) if tool.get('result_at') else start))
                if tool['tool_name'] in _JOIN_TOOLS[provider] and tool.get('result_at'):
                    m.joins.append(_ts(tool['result_at']))
            users = [_ts(e['timestamp']) for e in events if e['event_type'] == 'user_message']
            tools = [_ts(e['timestamp']) for e in events if e['event_type'] == 'tool_result']
            outs = [_ts(e['timestamp']) for e in events if e['event_type'] in _OUTPUT_EVENTS]
            kind = row.get('first_input_event_type')
            ready = min(users) if kind == 'user_message' and users else (max(tools) if tools else None)
            sessions[row['session_id']].append((row['round_index'], Round(
                input_tokens=row['input_tokens_total'] or 0,
                output_tokens=row['output_tokens'] or 0,
                reasoning_tokens=row.get('reasoning_output_tokens') or 0,
                kind=kind, input_ready=ready, last_output=max(outs) if outs else None)))
    return sessions, meta


def load_tracelab(path: str | Path = DEFAULT_PATH, *, provider: str = 'codex',
                  split_wait_s: float = 300.0, compaction_ratio: float = 0.5,
                  max_context: int | None = None, max_segments: int | None = None,
                  exclude_subagents: bool | None = None, exclude_compaction: bool | None = None,
                  ttft: float = 1e9, tpot: float = 1e9) -> tuple[list[Request], LoadReport]:
    """Return the head Request of every segment, plus load statistics.

    exclude_subagents drops sessions that launch a sub-agent or run as one;
    exclude_compaction drops sessions whose input ever falls below
    compaction_ratio of the previous call. Claude (v0) requires both: its
    sub-agent links and compaction rules are not implemented, and with them
    excluded every session is an append-only chain (Claude keeps thinking in
    context, and records no separate reasoning count to drop).

    ttft/tpot are placeholders required by the scheduler contract; the target
    metric is per-call end-to-end latency (benchmark/docs/tracelab.md).
    """
    if provider not in _LAUNCH_TOOLS:
        raise ValueError(f'Unknown provider {provider!r}')
    if exclude_subagents is None:
        exclude_subagents = provider == 'claude'
    if exclude_compaction is None:
        exclude_compaction = provider == 'claude'
    if provider == 'claude' and not (exclude_subagents and exclude_compaction):
        raise NotImplementedError('Claude sub-agent links and compaction are not implemented (v0)')
    if not (split_wait_s > 0 and 0 < compaction_ratio < 1):
        raise ValueError('split_wait_s must be positive and compaction_ratio in (0, 1)')
    report = LoadReport()
    heads: list[Request] = []
    sessions, meta = _read_rounds(Path(path), provider)
    involved = _subagent_sessions(meta, provider) if exclude_subagents else set()
    for session_id, rows in sorted(sessions.items()):
        report.sessions += 1
        rows.sort(key=lambda item: item[0])
        if session_id in involved:
            report.sessions_dropped_subagents += 1
            report.rounds_dropped_sessions += len(rows)
            continue
        sized = [r for _, r in rows if r.input_tokens > 0]  # zero-input rows are dropped below
        if exclude_compaction and any(y.input_tokens < compaction_ratio * x.input_tokens
                                      for x, y in zip(sized, sized[1:])):
            report.sessions_dropped_compaction += 1
            report.rounds_dropped_sessions += len(rows)
            continue
        rounds = []
        for _, r in rows:
            if r.input_tokens <= 0 or r.output_tokens <= 0:
                report.dropped_rows += 1
                continue
            r.reasoning_tokens = min(r.reasoning_tokens, r.output_tokens)
            rounds.append(r)
        for head in session_chains(session_id, rounds, report, split_wait_s=split_wait_s,
                                   compaction_ratio=compaction_ratio, max_context=max_context,
                                   ttft=ttft, tpot=tpot):
            heads.append(head)
            if max_segments is not None and report.segments >= max_segments:
                return heads, report
    return heads, report


def session_chains(session_id: str, rounds: list[Round], report: LoadReport, *,
                   split_wait_s: float, compaction_ratio: float, max_context: int | None,
                   ttft: float, tpot: float):
    """Yield the head Request of each segment of one session's ordered rounds."""
    # Split at long human waits; each piece keeps the gap to its next round.
    pieces: list[list[tuple[Round, float]]] = []
    current: list[tuple[Round, float]] = []
    for prev, r in zip([None] + rounds[:-1], rounds):
        gap = 0.0
        if prev is not None and prev.last_output is not None and r.input_ready is not None:
            gap = max(0.0, r.input_ready - prev.last_output)
        if prev is not None and r.kind == 'user_message' and gap > split_wait_s:
            pieces.append(current)
            current = []
            report.splits += 1
        current.append((r, gap))
    if current:
        pieces.append(current)
    for piece in pieces:
        seg_rounds = [r for r, _ in piece]
        if max_context is not None and max(r.input_tokens + r.output_tokens for r in seg_rounds) > max_context:
            report.dropped_segments_context += 1
            continue
        report.segments += 1  # also the segment's uid: unique within one load
        segment = Segment(report.segments, seg_rounds, compaction_ratio)
        report.compactions += segment.compactions
        report.truncations += segment.truncations
        reqs = [Request(arrival=0.0, cached_len=0, context_len=r.input_tokens,
                        output_len=r.output_tokens, ttft=ttft, tpot=tpot,
                        thinking_len=r.reasoning_tokens, session_id=session_id,
                        segment=segment, round_in_segment=i)
                for i, r in enumerate(seg_rounds)]
        reqs[0].call_id = 0
        for i in range(len(reqs) - 1):
            gap, kind = piece[i + 1][1], piece[i + 1][0].kind
            reqs[i].next_req = (gap, reqs[i + 1])
            reqs[i].next_gap_kind = 'human' if kind == 'user_message' else 'tool'
            reqs[i + 1].call_id = 0 if kind == 'user_message' else reqs[i].call_id + 1
        report.requests += len(reqs)
        yield reqs[0]
