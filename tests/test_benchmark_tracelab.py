"""TraceLab Codex loader: segment splitting, gaps, and prompt-structure reconstruction."""

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.tracelab import block_hashes, load_tracelab


def row(session, idx, inp, out, kind, *, reasoning=0, ready=None, last_out=None, provider='codex'):
    events = []
    if ready is not None:
        events.append({'event_type': 'user_message' if kind == 'user_message' else 'tool_result',
                       'timestamp': f'2026-06-01T00:{ready // 60:02d}:{ready % 60:02d}.000Z'})
    if last_out is not None:
        events.append({'event_type': 'text', 'timestamp': f'2026-06-01T00:{last_out // 60:02d}:{last_out % 60:02d}.000Z'})
    return {'provider': provider, 'session_id': session, 'round_index': idx,
            'input_tokens_total': inp, 'output_tokens': out, 'reasoning_output_tokens': reasoning,
            'first_input_event_type': kind, 'timing_events': events}


class TraceLabLoaderTests(unittest.TestCase):
    def load(self, rows, **kwargs):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'trace.jsonl.gz'
        with gzip.open(path, 'wt') as stream:
            for r in rows:
                stream.write(json.dumps(r) + '\n')
        return load_tracelab(path, **kwargs)

    def chain(self, head):
        reqs, gaps = [head], []
        while reqs[-1].next_req:
            gap, nxt = reqs[-1].next_req
            gaps.append((gap, reqs[-1].next_gap_kind))
            reqs.append(nxt)
        return reqs, gaps

    def test_within_turn_is_append_only_and_carries_reasoning(self):
        heads, report = self.load([
            row('s', 0, 1000, 100, 'user_message', reasoning=40, ready=0, last_out=10),
            row('s', 1, 1150, 50, 'tool_result', reasoning=20, ready=12, last_out=20),
        ])
        (r0, r1), gaps = self.chain(heads[0])
        self.assertEqual(gaps, [(2.0, 'tool')])
        p0, o0 = r0.segment.spans(0)
        p1, _ = r1.segment.spans(1)
        self.assertEqual(p1[:len(p0) + len(o0)], p0 + o0)          # prompt_1 extends prompt_0 + output_0
        self.assertEqual(sum(n for _, n in p1), 1150)
        self.assertEqual([n for _, n in o0], [40, 60])            # reasoning first, then visible
        h0 = block_hashes(p0 + o0, 16)
        self.assertEqual(block_hashes(p1, 16)[:len(h0)], h0)      # full prefix hit
        self.assertEqual(report.truncations + report.compactions, 0)

    def test_user_turn_drops_previous_turn_reasoning_and_breaks_prefix(self):
        heads, _ = self.load([
            row('s', 0, 1000, 100, 'user_message', reasoning=40, ready=0, last_out=10),
            row('s', 1, 1150, 100, 'tool_result', reasoning=30, ready=12, last_out=20),
            row('s', 2, 1250, 10, 'user_message', ready=40, last_out=50),   # 1150+100-70 dropped = 1180, +70 new
        ])
        reqs, gaps = self.chain(heads[0])
        self.assertEqual(gaps, [(2.0, 'tool'), (20.0, 'human')])
        seg = reqs[0].segment
        p0, _ = seg.spans(0)
        p2, _ = seg.spans(2)
        self.assertEqual(sum(n for _, n in p2), 1250)
        self.assertEqual(p2[:len(p0)], p0)                         # first prompt survives
        self.assertNotIn(seg.spans(0)[1][0], p2)                   # round-0 reasoning gone
        h_old = block_hashes(seg.spans(1)[0], 16)
        h_new = block_hashes(p2, 16)
        shared = next(i for i, (a, b) in enumerate(zip(h_old, h_new)) if a != b)
        self.assertEqual(shared, 1000 // 16)                       # prefix breaks at first dropped reasoning

    def test_long_human_wait_splits_segment(self):
        heads, report = self.load([
            row('s', 0, 1000, 10, 'user_message', ready=0, last_out=5),
            row('s', 1, 1020, 10, 'user_message', ready=605, last_out=610),
            row('s', 2, 1040, 10, 'tool_result', ready=611, last_out=615),
        ], split_wait_s=300)
        self.assertEqual((report.segments, report.splits, report.requests), (2, 1, 3))
        self.assertIsNone(heads[0].next_req)
        reqs, _ = self.chain(heads[1])
        self.assertEqual([r.context_len for r in reqs], [1020, 1040])
        self.assertEqual(sum(n for _, n in reqs[0].segment.spans(0)[0]), 1020)   # cold, full context

    def test_compaction_and_truncation(self):
        heads, report = self.load([
            row('s', 0, 1000, 100, 'user_message', ready=0, last_out=5),
            row('s', 1, 1050, 10, 'tool_result', ready=6, last_out=7),     # carried 1100 > 1050: truncate
            row('s', 2, 300, 10, 'tool_result', ready=8, last_out=9),      # < 0.5 * carried: compaction
        ])
        self.assertEqual((report.truncations, report.compactions), (1, 1))
        seg = heads[0].segment
        self.assertEqual(sum(n for _, n in seg.spans(1)[0]), 1050)
        p2, _ = seg.spans(2)
        self.assertEqual(len(p2), 1)
        self.assertNotIn(p2[0][0], [s for s, _ in seg.spans(1)[0]])

    def test_filters_and_rewind(self):
        heads, report = self.load([
            row('s', 0, 1000, 0, 'user_message'),                          # zero output: dropped
            row('s', 1, 1000, 10, 'user_message'),
            row('t', 0, 5000, 10, 'user_message'),                          # over max_context
            row('c', 0, 10, 10, 'user_message', provider='claude'),         # other provider
        ], max_context=2000)
        self.assertEqual((report.dropped_rows, report.dropped_segments_context, report.segments), (1, 1, 1))
        seg = heads[0].segment
        self.assertEqual(seg.spans(0), seg.spans(0))
        with self.assertRaises(IndexError):
            seg.spans(1)


if __name__ == '__main__':
    unittest.main()


def claude_row(session, idx, inp, out, kind, *, t, project='p', tools=None):
    stamp = lambda s: f'2026-06-01T00:{s // 60:02d}:{s % 60:02d}.000Z'
    events = [{'event_type': 'user_message' if kind == 'user_message' else 'tool_result', 'timestamp': stamp(t)},
              {'event_type': 'text', 'timestamp': stamp(t + 2)}]
    return {'provider': 'claude', 'project': project, 'session_id': session, 'round_index': idx,
            'input_tokens_total': inp, 'output_tokens': out, 'reasoning_output_tokens': None,
            'first_input_event_type': kind, 'timing_events': events, 'tools': tools or []}


class ClaudeV0LoaderTests(TraceLabLoaderTests):
    def test_claude_keeps_plain_chains_and_drops_subagents_and_compaction(self):
        agent = [{'tool_name': 'Agent', 'tool_call_id': 'c1', 'emitted_at': '2026-06-01T00:00:12.000Z',
                  'result_at': '2026-06-01T00:00:40.000Z'}]
        heads, report = self.load([
            # plain chain: kept
            claude_row('plain', 0, 1000, 100, 'user_message', t=0),
            claude_row('plain', 1, 1150, 50, 'tool_result', t=5),
            claude_row('plain', 2, 1260, 30, 'user_message', t=20),   # new user turn: still append-only
            # parent launching a sub-agent: dropped
            claude_row('parent', 0, 2000, 100, 'user_message', t=10, tools=agent),
            claude_row('parent', 1, 2200, 50, 'tool_result', t=41),
            # child running inside the parent's Agent window, same project: dropped
            claude_row('child', 0, 500, 20, 'user_message', t=13),
            claude_row('child', 1, 600, 20, 'tool_result', t=20),
            # same timing but another project: not a child, kept
            claude_row('other', 0, 500, 20, 'user_message', t=13, project='q'),
            # compaction (input falls below half): dropped
            claude_row('compact', 0, 5000, 100, 'user_message', t=0),
            claude_row('compact', 1, 1000, 100, 'tool_result', t=5),
        ], provider='claude')
        self.assertEqual((report.sessions_dropped_subagents, report.sessions_dropped_compaction), (2, 1))
        self.assertEqual(report.rounds_dropped_sessions, 6)
        self.assertEqual(sorted(h.session_id for h in heads), ['other', 'plain'])
        plain = next(h for h in heads if h.session_id == 'plain')
        reqs, gaps = self.chain(plain)
        self.assertEqual([g[1] for g in gaps], ['tool', 'human'])
        seg = plain.segment
        for i in range(2):  # every prompt extends the previous prompt + its whole output (thinking kept)
            p, o = seg.spans(i)
            self.assertEqual(seg.spans(i + 1)[0][:len(p) + len(o)], p + o)
        self.assertEqual((report.compactions, report.truncations), (0, 0))

    def test_claude_requires_the_v0_filters(self):
        with self.assertRaises(NotImplementedError):
            self.load([claude_row('s', 0, 100, 10, 'user_message', t=0)], provider='claude', exclude_compaction=False)

    def test_codex_filters_are_opt_in(self):
        rows = [row('s', 0, 1000, 10, 'user_message'), row('s', 1, 300, 10, 'tool_result')]
        self.assertEqual(self.load(rows)[1].sessions_dropped_compaction, 0)
        self.assertEqual(self.load(rows, exclude_compaction=True)[1].sessions_dropped_compaction, 1)
