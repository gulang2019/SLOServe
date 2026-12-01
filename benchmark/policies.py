"""Memory policies: each one specializes admission and allocation (see memory.MemManager).

FCFS never preempts at admission. SRPT, LMF and Joint rank requests by a key
(lower runs first) and, both at admission and when a running request cannot
grow, preempt running requests whose key is strictly larger, largest first:

* SRPT:  expected remaining execution time of the current turn (oracle lengths);
* LMF:   memory footprint, the full sequence length (stable, so no ping-pong);
* Joint: footprint x remaining turn time.

Remaining turn time = rest of the current call + solo GPU time of the later calls of the
turn (those reached through tool gaps); tool waits are excluded (no GPU, no KV held).
"""

from .memory import MemManager, Allocation
from .struct import Batch


class FCFS(MemManager):
    """Admit in arrival order with head-of-line blocking; never preempt at admission.

    On out-of-memory during allocation, preempt the newest running request; a
    request with nothing newer to evict preempts itself.
    """

    def _admit(self, waiting, running):
        admitted = {}
        for rid in sorted(waiting, key=lambda r: (waiting[r].arrival, r)):
            ok, hit, load = self.mem.try_admit(waiting[rid])
            if not ok:
                break
            admitted[rid] = (hit, load)
        return admitted, []

    def allocate(self, batch, running):
        key = lambda r: (running[r].arrival, r)
        newest_first = sorted(running, key=key, reverse=True)
        gone, kept = set(), set()
        for rid, n in sorted(batch.n_scheduled_tokens, key=lambda item: key(item[0])):
            if rid in gone:
                continue
            inst = running[rid]
            while not self.mem.grow(inst, inst.n_completed_tokens + n):
                victim = next((v for v in newest_first
                               if v not in gone and v != rid and key(v) > key(rid)), rid)
                self.mem.free(running[victim])
                gone.add(victim)
                kept.discard(victim)
                if victim == rid:
                    break
            else:
                kept.add(rid)
        return Allocation(Batch([(r, n) for r, n in batch.n_scheduled_tokens if r in kept]), sorted(gone))


def remaining_time(inst, mem, perf_model) -> float:
    """Solo execution time left for the current call: rest of the prompt, then one step per output."""
    context = inst.resume_context_len()
    done = inst.n_completed_tokens
    if not inst.blocks:  # waiting: assume the prefix cache (GPU or CPU) serves its hit
        done = max(done, min(mem.prefix_hit(inst)[1] * mem.block_size, context - 1))
    t = perf_model([(done, context - done)]) if done < context else 0.0
    decode_steps = inst.total_tokens - max(done, context)
    return t + decode_steps * perf_model([(context, 1)]) if decode_steps > 0 else t


def call_time(req, prev, perf_model) -> float:
    """Solo time of a later call: prefill what the previous prompt + output does not cover, then decode."""
    hit = min(prev.context_len + prev.output_len, req.context_len - 1)
    t = perf_model([(hit, req.context_len - hit)])
    return t + (req.output_len - 1) * perf_model([(req.context_len, 1)]) if req.output_len > 1 else t


class TurnRest:
    """Solo GPU time of the calls after a request in its turn, memoized per request."""

    def __init__(self, perf_model):
        self.perf_model, self.memo = perf_model, {}

    def __call__(self, req) -> float:
        path = []  # walk forward to the turn's end (or a memoized call), then fill back
        while id(req) not in self.memo and req.next_req and req.next_gap_kind == 'tool':
            path.append(req)
            req = req.next_req[1]
        rest = self.memo.setdefault(id(req), 0.0)
        for prev in reversed(path):
            rest += call_time(prev.next_req[1], prev, self.perf_model)
            self.memo[id(prev)] = rest
        return rest


def admit_with_preemption(mem, waiting, running, key):
    """Admit in key order; free running requests with a larger key to make room."""
    admitted, gone = {}, []
    kr = {v: key(running[v]) for v in running}           # keys computed once per call
    kw = {r: key(waiting[r]) for r in waiting}
    victims = sorted(running, key=lambda v: (kr[v], v), reverse=True)
    for rid in sorted(waiting, key=lambda r: (kw[r], r)):
        inst = waiting[rid]
        short = mem.admission_shortfall(inst)
        if short > 0:
            chosen, counts, freed = [], {}, 0  # running count of blocks the chosen victims free
            for v in victims:
                if v in gone or kr[v] <= kw[rid]:
                    continue
                chosen.append(v)
                for b in running[v].blocks:
                    counts[b.idx] = counts.get(b.idx, 0) + 1
                    freed += counts[b.idx] == b.reference_cnt
                if freed >= short:
                    break
            if freed < short:
                continue  # even all eligible victims would not make room
            for v in chosen:
                mem.free(running[v])
                gone.append(v)
        ok, hit, load = mem.try_admit(inst)
        if ok:
            admitted[rid] = (hit, load)
    return admitted, gone


def allocate_with_preemption(mem, batch, running, key):
    """Grow in key order; on failure free the largest-key running request, else yield."""
    keys = {r: (key(running[r]), r) for r in running}
    largest_first = sorted(running, key=keys.get, reverse=True)
    gone, kept = set(), set()
    for rid, n in sorted(batch.n_scheduled_tokens, key=lambda item: keys[item[0]]):
        if rid in gone:
            continue
        inst = running[rid]
        while not mem.grow(inst, inst.n_completed_tokens + n):
            victim = next((v for v in largest_first
                           if v not in gone and v != rid and keys[v] > keys[rid]), rid)
            mem.free(running[victim])
            gone.add(victim)
            kept.discard(victim)
            if victim == rid:
                break
        else:
            kept.add(rid)
    return Allocation(Batch([(r, n) for r, n in batch.n_scheduled_tokens if r in kept]), sorted(gone))


class SRPT(MemManager):
    """Shortest remaining turn time first; preempt the longest remaining."""

    def __init__(self, mem, perf_model):
        super().__init__(mem, perf_model)
        self.turn_rest = TurnRest(perf_model)

    def _key(self, inst):
        return remaining_time(inst, self.mem, self.perf_model) + self.turn_rest(inst.req)

    def _admit(self, waiting, running):
        return admit_with_preemption(self.mem, waiting, running, self._key)

    def allocate(self, batch, running):
        return allocate_with_preemption(self.mem, batch, running, self._key)


class LMF(MemManager):
    """Largest memory first to be preempted; smallest footprint admitted first."""

    def _key(self, inst):
        return inst.total_tokens

    def _admit(self, waiting, running):
        return admit_with_preemption(self.mem, waiting, running, self._key)

    def allocate(self, batch, running):
        return allocate_with_preemption(self.mem, batch, running, self._key)


class Joint(MemManager):
    """Preempt the request with the largest footprint x remaining turn time."""

    def __init__(self, mem, perf_model):
        super().__init__(mem, perf_model)
        self.turn_rest = TurnRest(perf_model)

    def _key(self, inst):
        return inst.total_tokens * (remaining_time(inst, self.mem, self.perf_model) + self.turn_rest(inst.req))

    def _admit(self, waiting, running):
        return admit_with_preemption(self.mem, waiting, running, self._key)

    def allocate(self, batch, running):
        return allocate_with_preemption(self.mem, batch, running, self._key)


POLICIES = {'fcfs': FCFS, 'srpt': SRPT, 'lmf': LMF, 'joint': Joint}
