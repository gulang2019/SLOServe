"""KV mechanism, scheduler contract with partial batches/preemption, and end-to-end memory-bound runs."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.main import run
from benchmark.memory import PagedKVCache
from benchmark.perf_model import PerfModel
from benchmark.policies import FCFS
from benchmark.scheduler.greedy import GreedyScheduler
from benchmark.struct import Batch, Clock, Request, RequestInstance
from benchmark.tracelab import Round, Segment

BS = 16


def chain(uid, rounds, gap=1.0):
    """rounds: [(input, output, reasoning, kind)] -> head Request of a chain."""
    seg = Segment(uid, [Round(i, o, r, k, None, None) for i, o, r, k in rounds], 0.5)
    reqs = [Request(arrival=0.0, cached_len=0, context_len=i, output_len=o, ttft=1e9, tpot=1e9,
                    thinking_len=r, segment=seg, round_in_segment=j)
            for j, (i, o, r, _) in enumerate(rounds)]
    for a, b in zip(reqs, reqs[1:]):
        a.next_req, a.next_gap_kind = (gap, b), 'tool'
    return reqs[0]


def agent(uid, n_rounds=4, base=256, out=32, append=48):
    rounds, ctx = [], base
    for j in range(n_rounds):
        rounds.append((ctx, out, 0, 'user_message' if j == 0 else 'tool_result'))
        ctx += out + append
    return chain(uid, rounds)


def perf():
    return PerfModel('h', 'Qwen/Qwen2.5-7B-Instruct', 'tp1')


class KVMechanismTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.mem = PagedKVCache(self.clock, BS, num_blocks=64, kv_bytes_per_token=100, c2g_bandwidth=1e6)

    def inst(self, rid, head):
        return RequestInstance(rid, head)

    def test_prefix_reuse_after_free(self):
        head = agent(1)
        a = self.inst(0, head)
        ok, hit, load = self.mem.try_admit(a)
        self.assertEqual((ok, hit, load), (True, 0, 0))
        a.admit(0, hit)
        self.assertTrue(self.mem.grow(a, a.total_tokens))
        a.commit(1.0, a.total_tokens - a.n_completed_tokens)
        self.mem.commit(a)
        self.mem.free(a)
        b = self.inst(1, head.next_req[1])                 # next round extends a's prompt + output
        ok, hit, load = self.mem.try_admit(b)
        self.assertTrue(ok)
        self.assertEqual(hit, (256 + 32 - 1) // BS * BS)   # every full block of a's computed sequence
        self.assertEqual(load, 0)

    def test_eviction_falls_back_to_cpu_tier_with_load(self):
        head = agent(1)
        a = self.inst(0, head)
        _, hit, _ = self.mem.try_admit(a)
        a.admit(0, hit)
        self.assertTrue(self.mem.grow(a, a.total_tokens))
        a.commit(1.0, a.total_tokens - a.n_completed_tokens)
        self.mem.commit(a)
        self.mem.free(a)
        filler = self.inst(1, agent(2, base=60 * BS, out=1))  # needs nearly every block: evicts a's
        self.assertTrue(self.mem.try_admit(filler)[0])
        self.mem.free(filler)
        b = self.inst(2, head.next_req[1])
        ok, hit, load = self.mem.try_admit(b)
        self.assertTrue(ok)
        self.assertGreater(load, 0)                        # GPU copy gone, CPU copy loaded
        self.assertEqual(hit, (256 + 32 - 1) // BS * BS)
        self.assertGreater(self.mem.load(load), self.clock.now)

    def test_admission_is_all_or_nothing_and_freeable_counts_shared_once(self):
        big = self.inst(0, agent(1, base=70 * BS))
        self.assertEqual(self.mem.try_admit(big), (False, 0, 0))
        self.assertEqual(self.mem.n_available, 64)
        a, b = self.inst(1, agent(3)), self.inst(2, agent(4))
        self.mem.try_admit(a)
        self.mem.try_admit(b)
        self.assertEqual(self.mem.freeable([a, b]), len(a.blocks) + len(b.blocks))


class SchedulerContractTests(unittest.TestCase):
    def test_partial_commit_preempt_cancel_and_resume(self):
        clock = Clock()
        s = GreedyScheduler(clock, max_batch_tokens=64)
        r = lambda: Request(arrival=0.0, cached_len=0, context_len=40, output_len=5, ttft=1e9, tpot=1e9)
        s.add_request(0, r())
        s.add_request(1, r())
        proposal = s.schedule()
        self.assertEqual(proposal.n_scheduled_tokens, [(0, 40), (1, 24)])
        s.preempt_request(1)                               # victim inside the outstanding proposal
        clock.now = 1.0
        with self.assertRaises(RuntimeError):              # token counts must match the proposal
            s.on_batch_complete(Batch([(0, 20)]), 0.0, 1.0)
        s.on_batch_complete(Batch([(0, 40)]), 0.0, 1.0)
        self.assertEqual(s._requests[0].computed, 40)
        s.schedule()
        s.cancel()
        s.add_request(1, Request(arrival=0.0, cached_len=10, context_len=40, output_len=5, ttft=1e9, tpot=1e9))
        self.assertEqual(s._requests[1].computed, 10)


class EndToEndTests(unittest.TestCase):
    def simulate(self, num_blocks, n_agents=6, concurrency=3):
        clock = Clock()
        mem = PagedKVCache(clock, BS, num_blocks=num_blocks, kv_bytes_per_token=1000, c2g_bandwidth=1e9)
        heads = [agent(uid, n_rounds=4, base=200 + 40 * uid) for uid in range(1, n_agents + 1)]
        p = perf()
        stats = run(clock, heads, GreedyScheduler(clock, max_batch_tokens=512), p, FCFS(mem, p),
                    concurrency=concurrency)
        return stats, mem

    def test_ample_memory_no_preemption_and_reuse(self):
        stats, mem = self.simulate(num_blocks=4096)
        self.assertEqual(stats['n_requests_total'], 24)
        self.assertEqual(stats['n_preemptions'], 0)
        self.assertEqual(stats['recomputed_tokens'], 0)
        self.assertGreater(stats['gpu_hit_rate'], 0.5)    # later rounds reuse the previous round
        self.assertTrue(math.isfinite(stats['p99_call_latency']))
        self.assertGreater(stats['turn_throughput_per_h'], 0)  # each agent is one turn; some start in the window
        self.assertEqual(mem.n_available, 4096)           # everything freed (cached or free)

    def test_scarce_memory_preempts_and_finishes(self):
        stats, mem = self.simulate(num_blocks=60)
        self.assertEqual(stats['n_requests_total'], 24)
        self.assertGreater(stats['n_preemptions'], 0)
        self.assertGreaterEqual(stats['recomputed_tokens'], 0)
        self.assertEqual(mem.n_available, 60)

    def test_request_larger_than_gpu_is_rejected(self):
        with self.assertRaises(ValueError):
            self.simulate(num_blocks=10)

    def test_turn_latency_spans_tool_waits_and_splits_at_human_gaps(self):
        # one agent, rounds 0-1 are one turn, rounds 2-3 the next (human gap of 5 s between)
        head = agent(1, n_rounds=4)
        third = head.next_req[1].next_req[1]
        head.next_req[1].next_req, head.next_req[1].next_gap_kind = (5.0, third), 'human'
        clock = Clock()
        mem = PagedKVCache(clock, BS, num_blocks=4096, kv_bytes_per_token=1000, c2g_bandwidth=1e9)
        p = perf()
        stats = run(clock, [head], GreedyScheduler(clock, max_batch_tokens=512), p, FCFS(mem, p), concurrency=1)
        self.assertEqual(stats['n_turns'], 2)
        # turn = first call's arrival -> last call's finish: each turn holds one 1 s tool gap, not the 5 s human gap
        self.assertAlmostEqual(stats['mean_turn_latency'], stats['mean_turn_llm'] + 1.0)
        self.assertGreater(stats['mean_turn_llm'], 0)


if __name__ == '__main__':
    unittest.main()


from benchmark.policies import POLICIES


class PolicySuiteTests(unittest.TestCase):
    """Every policy, in both allocation modes, must finish a memory-bound run cleanly."""

    def simulate(self, policy, chunk, num_blocks=60, n_agents=8, concurrency=4):
        clock = Clock()
        mem = PagedKVCache(clock, BS, num_blocks=num_blocks, kv_bytes_per_token=1000,
                           c2g_bandwidth=1e9, prompt_chunk_tokens=chunk)
        heads = [agent(uid, n_rounds=4, base=150 + 45 * uid) for uid in range(1, n_agents + 1)]
        p = perf()
        stats = run(clock, heads, GreedyScheduler(clock, max_batch_tokens=128), p,
                    POLICIES[policy](mem, p), concurrency=concurrency)
        return stats, mem

    def test_all_policies_both_modes_finish_and_release_memory(self):
        for policy in POLICIES:
            for chunk in (None, 128):
                with self.subTest(policy=policy, chunk=chunk):
                    stats, mem = self.simulate(policy, chunk)
                    self.assertEqual(stats['n_requests_total'], 32)
                    self.assertEqual(mem.n_available, mem.num_blocks)
                    self.assertTrue(math.isfinite(stats['mean_call_latency']))

    def test_chunked_prompt_allocation_preempts_during_prefill(self):
        reserved, _ = self.simulate('fcfs', None)
        chunked, _ = self.simulate('fcfs', 128)
        self.assertGreater(chunked['n_preemptions'], reserved['n_preemptions'])


class AdmissionPreemptionTests(unittest.TestCase):
    """A short newcomer facing a full GPU: who gets preempted at admission."""

    def setup(self, policy):
        clock = Clock()
        mem = PagedKVCache(clock, BS, num_blocks=40, kv_bytes_per_token=1000, c2g_bandwidth=1e9)
        p = perf()
        pol = POLICIES[policy](mem, p)
        running = {}
        for rid, (base, out) in enumerate([(300, 200), (200, 20)]):   # 0: long + large, 1: medium
            inst = RequestInstance(rid, agent(10 + rid, n_rounds=1, base=base, out=out))
            ok, hit, _ = mem.try_admit(inst)
            self.assertTrue(ok)
            inst.admit(0, hit)
            running[rid] = inst
        newcomer = RequestInstance(9, agent(20, n_rounds=1, base=150, out=5))
        return pol, {9: newcomer}, running, mem

    def test_fcfs_never_preempts_at_admission(self):
        pol, waiting, running, _ = self.setup('fcfs')
        adm = pol.admit(waiting, running)
        self.assertEqual((adm.admitted, adm.preempted), ([], []))

    def test_key_policies_preempt_the_largest_key_first(self):
        for policy in ('srpt', 'lmf', 'joint'):
            with self.subTest(policy=policy):
                pol, waiting, running, mem = self.setup(policy)
                adm = pol.admit(waiting, running)
                self.assertEqual(adm.preempted, [0])          # long and large: largest key everywhere
                self.assertEqual(adm.admitted, [9])
                self.assertEqual(running[0].blocks, [])


from benchmark.policies import TurnRest, call_time


class TurnRestTests(unittest.TestCase):
    def test_sums_later_calls_of_the_turn_only(self):
        head = agent(1, n_rounds=4)
        r1, r2 = head.next_req[1], head.next_req[1].next_req[1]
        r3 = r2.next_req[1]
        r1.next_gap_kind = 'human'  # turns: [head, r1], [r2, r3]
        p = perf()
        rest = TurnRest(p)
        self.assertAlmostEqual(rest(head), call_time(r1, head, p))
        self.assertEqual(rest(r1), 0.0)
        self.assertAlmostEqual(rest(r2), call_time(r3, r2, p))
        self.assertEqual(rest(r3), 0.0)
        # memoized values agree with a fresh walk started mid-chain
        self.assertAlmostEqual(TurnRest(p)(r2), rest(r2))
        # call_time charges only what the previous prompt + output does not cover
        decode = (r1.output_len - 1) * p([(r1.context_len, 1)])
        self.assertLess(call_time(r1, head, p), p([(0, r1.context_len)]) + decode)
