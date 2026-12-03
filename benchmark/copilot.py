"""Load the Azure GitHub Copilot coding-agent trace (2026) as closed-loop request chains.

Each line of a shard is one session: ``turns[]`` (one per user message), each with
``llm_calls[]``. A call's ``timestamp`` is when it ended (1 s resolution); it started
``duration_ms`` earlier. Sessions become chains exactly as TraceLab Codex does
(``tracelab.session_chains``): split at human waits above ``split_wait_s``, prompt
structure rebuilt append-only from token counts (see benchmark/docs/copilot.md).
Copilot records no reasoning count, so nothing is dropped at a user turn.
"""

import gzip
import json
from datetime import datetime
from pathlib import Path

from .struct import Request
from .tracelab import LoadReport, Round, session_chains

DEFAULT_PATH = Path(__file__).resolve().parents[1] / 'assets/datasets/copilot/date=2026-06-01'


def _ts(s: str) -> float:
    return datetime.fromisoformat(s[:19] + '+00:00').timestamp()


def _rounds(session: dict) -> list[Round]:
    """Calls with recorded tokens, in order; a call is a user turn if it opens one."""
    rounds = []
    for turn in session['turns']:
        for i, call in enumerate(turn['llm_calls']):
            tokens = call['tokens']
            if not tokens['prompt'] or not tokens['completion']:
                continue  # failed or cancelled before tokens were counted
            end = _ts(call['timestamp'])
            rounds.append(Round(input_tokens=tokens['prompt'], output_tokens=tokens['completion'],
                                reasoning_tokens=0, kind='user_message' if i == 0 else 'tool_result',
                                input_ready=end - call['duration_ms'] / 1e3, last_output=end))
    return rounds


def load_copilot(path: str | Path = DEFAULT_PATH, *, model: str = 'Model A',
                 split_wait_s: float = 300.0, compaction_ratio: float = 0.5,
                 max_context: int | None = None, max_segments: int | None = None,
                 ttft: float = 1e9, tpot: float = 1e9) -> tuple[list[Request], LoadReport]:
    """Return the head Request of every segment, plus load statistics.

    path is one extracted day (``date=YYYY-MM-DD/`` holding ``shard-*.jsonl.gz``).
    Only sessions whose every call uses ``model`` are kept. Calls without token
    counts are dropped; a call is a user turn if it opens one. The gap before a
    call runs from the previous kept call's end to this call's start, so it
    includes tool time and any dropped calls. Other arguments as in load_tracelab.
    """
    if not (split_wait_s > 0 and 0 < compaction_ratio < 1):
        raise ValueError('split_wait_s must be positive and compaction_ratio in (0, 1)')
    shards = sorted(Path(path).glob('shard-*.jsonl.gz'))
    if not shards:
        raise FileNotFoundError(f'No shard-*.jsonl.gz in {path} (run benchmark/prepare_copilot.sh)')
    report = LoadReport()
    heads: list[Request] = []
    for shard in shards:
        with gzip.open(shard, 'rt') as stream:
            for line in stream:
                session = json.loads(line)
                report.sessions += 1
                calls = [c for t in session['turns'] for c in t['llm_calls']]
                if not calls or {c['model'] for c in calls} != {model}:
                    report.sessions_dropped_model += 1
                    report.rounds_dropped_sessions += len(calls)
                    continue
                rounds = _rounds(session)
                report.dropped_rows += len(calls) - len(rounds)
                for head in session_chains(session['session_id'], rounds, report,
                                           split_wait_s=split_wait_s, compaction_ratio=compaction_ratio,
                                           max_context=max_context, ttft=ttft, tpot=tpot):
                    heads.append(head)
                    if max_segments is not None and report.segments >= max_segments:
                        return heads, report
    return heads, report
