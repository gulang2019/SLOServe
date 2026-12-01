"""Measured per-call and per-turn latency on the real service, for the sweep plots' reference lines.

Turn latency = first call's input ready (the user message) -> last output of the
turn's last call, over the same turns the simulator replays (load_tracelab chains,
split at 'human' gaps; benchmark.main.turn_stats). Turns with a missing timestamp
are skipped.

Call latency = LLM latency (input ready -> last output) + the tool wait after the
call when the next call starts with a tool result, matching benchmark.main.summarize.
Input ready = latest user message / tool result before the call's first output,
from this row or the previous one (Codex can file a result in the requesting row).
Calls whose LLM latency exceeds 1 h are timestamp artifacts and are skipped.
"""

import gzip
import json
import math
from collections import defaultdict
from datetime import datetime

from .tracelab import DEFAULT_PATH, load_tracelab

_OUT = {'reasoning', 'text', 'tool_call'}
_ts = lambda s: datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def measured_call_latency(provider, sessions=None, path=DEFAULT_PATH):
    rows = defaultdict(list)
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['provider'] != provider or (sessions is not None and r['session_id'] not in sessions):
                continue
            ev = r.get('timing_events') or []
            inputs = [_ts(e['timestamp']) for e in ev if e['event_type'] in ('user_message', 'tool_result')]
            outs = [_ts(e['timestamp']) for e in ev if e['event_type'] in _OUT]
            rows[r['session_id']].append((r['round_index'], r.get('first_input_event_type'), inputs,
                                          min(outs) if outs else None, max(outs) if outs else None))
    calls = []
    for rs in rows.values():
        rs.sort(key=lambda x: x[0])
        ready = []
        prev_inputs, prev_out = [], None
        for _, kind, inputs, first_out, last_out in rs:
            t = None
            if first_out is not None:
                cands = [x for x in inputs + prev_inputs if x <= first_out]
                t = max(cands) if cands else prev_out
            ready.append(t)
            prev_inputs, prev_out = inputs, (last_out if last_out is not None else prev_out)
        for j, (_, kind, inputs, first_out, last_out) in enumerate(rs):
            if ready[j] is None or last_out is None or not 0 < last_out - ready[j] <= 3600:
                continue
            lat = last_out - ready[j]
            if j + 1 < len(rs) and rs[j + 1][1] == 'tool_result' and ready[j + 1] is not None:
                lat += max(0.0, ready[j + 1] - last_out)
            calls.append(lat)
    calls.sort()
    q = lambda p: calls[min(len(calls) - 1, int(p * len(calls)))]
    return {'n_calls': len(calls), 'mean_call_latency': math.fsum(calls) / len(calls),
            'p50_call_latency': q(0.5), 'p90_call_latency': q(0.9), 'p99_call_latency': q(0.99)}


def measured_turn_latency(heads):
    turns = []
    for head in heads:
        req, new_turn = head, True
        while req is not None:
            r = req.segment.rounds[req.round_in_segment]
            if new_turn:
                start, new_turn = r.input_ready, False
            if not req.next_req or req.next_gap_kind == 'human':
                if start is not None and r.last_output is not None and r.last_output > start:
                    turns.append(r.last_output - start)
                new_turn = True
            req = req.next_req[1] if req.next_req else None
    turns.sort()
    q = lambda p: turns[min(len(turns) - 1, int(p * len(turns)))]
    return {'n_turns': len(turns), 'mean_turn_latency': math.fsum(turns) / len(turns),
            'p50_turn_latency': q(0.5), 'p90_turn_latency': q(0.9), 'p99_turn_latency': q(0.99)}


def references(path=DEFAULT_PATH):
    codex = load_tracelab(path, provider='codex')[0]
    claude = load_tracelab(path, provider='claude')[0]
    claude_v0 = {h.session_id for h in claude}
    return {'codex': {**measured_call_latency('codex', path=path), **measured_turn_latency(codex)},
            'claude_v0': {**measured_call_latency('claude', claude_v0, path), **measured_turn_latency(claude)}}


if __name__ == '__main__':
    print(json.dumps(references(), indent=1))
