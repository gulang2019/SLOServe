"""Paged KV cache mechanism and the memory-policy contract.

Mechanism (PagedKVCache): fixed GPU blocks; a prefix cache keyed by chained
block hashes (equal hash => equal prefix, as in vLLM v1); freed blocks keep
their hash and sit in an LRU queue until evicted. Every full block is
written through to the CPU tier (CpuTier, infinite unless given a capacity),
so a GPU miss on a block still in host memory is a CPU hit that costs a
transfer over the CPU->GPU link; one evicted from host memory is recomputed.

Policy (MemManager subclasses): decide which waiting requests are admitted
and which running requests are preempted. Policies call the mechanism only.
"""

import heapq
import math
import random
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Mapping

from .struct import RequestInstance, KVCacheBlock, Clock, RID, Batch
from .perf_model import PerfModel


@dataclass
class Link:
    clock: Clock
    bw: float  # bytes per second
    last_finish_time: float = 0.0

    def add_req(self, size: int):
        if size == 0: return self.clock.now
        self.last_finish_time = max(self.clock.now, self.last_finish_time) + size / self.bw
        return self.last_finish_time


@dataclass
class KVStats:
    admitted_tokens: int = 0  # prompt tokens at admission (context' of each admission)
    gpu_hit_tokens: int = 0
    cpu_hit_tokens: int = 0   # hits served by a CPU->GPU load
    cpu_missed_tokens: int = 0  # computed before, in neither GPU nor CPU at admission: recomputed
    new_tokens: int = 0         # never computed before
    loaded_bytes: int = 0


class CpuTier:
    """Host KV tier, shared by the caches of one host: write-through, LRU eviction of leaf blocks.

    capacity_blocks None is infinite. Block hashes are chained, so a block is
    usable only with its whole prefix: only leaves (blocks with no cached child)
    are evicted, least recently used first, so a session loses its KV from the
    tail and keeps a usable head. A block is used when written or hit.

    release(owner) marks a finished segment: its blocks stay until evicted
    (an infinite tier only counts them) and no longer count as reusable.
    """

    def __init__(self, clock: Clock, capacity_blocks: int | None = None):
        if capacity_blocks is not None and capacity_blocks < 1:
            raise ValueError('capacity_blocks must be positive or None')
        self.clock, self.capacity = clock, capacity_blocks
        self._last: dict = {}        # hash -> last use time, for cached blocks
        self._parent: dict = {}      # hash -> cached parent hash or None
        self._children: dict = {}    # hash -> number of cached children
        self._owner: dict = {}       # hash -> owner key (the segment), finite tier only
        self._owner_hashes = defaultdict(list)  # owner key -> hashes it wrote
        self.owner_blocks = Counter()  # owner key -> cached blocks
        self._dead: set = set()      # released owners
        self.n_dead = 0              # cached blocks of released owners (counted, not stored, if infinite)
        self._n_dropped = 0          # released blocks an infinite tier stopped storing
        self._leaves: list = []      # heap of (last use, seq, hash), stale entries skipped
        self._seq = 0
        self.ever: set = set()       # every hash ever written: a reusable block not cached is a miss
        self.n_evicted = 0
        # one tuple per admission: (time, admitted, GPU hit, CPU hit, missed, tokens before the missed run)
        self.admissions: list[tuple[float, int, int, int, int, int]] = []

    def __contains__(self, h) -> bool:
        return h in self._last

    def __len__(self) -> int:
        """Blocks in host memory."""
        return len(self._last) + self._n_dropped

    def _push_leaf(self, h) -> None:
        heapq.heappush(self._leaves, (self._last[h], self._seq, h))
        self._seq += 1

    def touch(self, hashes) -> None:
        if self.capacity is None:
            return
        now = self.clock.now
        for h in hashes:
            if h in self._last:
                self._last[h] = now
                if not self._children[h]:
                    self._push_leaf(h)

    def write(self, h, parent, owner) -> None:
        self.ever.add(h)
        if h in self._last:
            self.touch((h,))
            return
        self._last[h] = self.clock.now
        self._owner_hashes[owner].append(h)
        self.owner_blocks[owner] += 1
        if self.capacity is None:
            return
        self._children[h] = 0
        self._parent[h] = parent if parent in self._last else None
        if self._parent[h] is not None:
            self._children[parent] += 1
        self._owner[h] = owner
        self._push_leaf(h)
        while len(self._last) > self.capacity:
            self._evict()

    def release(self, owner) -> None:
        """The owner (a segment) has finished: its blocks are never reused."""
        if owner in self._dead:
            return
        self._dead.add(owner)
        hashes = self._owner_hashes.pop(owner, [])
        self.ever.difference_update(hashes)
        self.n_dead += self.owner_blocks[owner]
        if self.capacity is None:
            for h in hashes:
                if self._last.pop(h, None) is not None:
                    self._n_dropped += 1
            del self.owner_blocks[owner]

    def _evict(self) -> None:
        while True:
            t, _, h = heapq.heappop(self._leaves)
            if self._last.get(h) == t and not self._children[h]:
                break
        del self._last[h], self._children[h]
        parent = self._parent.pop(h)
        owner = self._owner.pop(h)
        self.owner_blocks[owner] -= 1
        if not self.owner_blocks[owner]:
            del self.owner_blocks[owner]
        if owner in self._dead:
            self.n_dead -= 1
        if parent is not None:
            self._children[parent] -= 1
            if not self._children[parent]:
                self._push_leaf(parent)
        self.n_evicted += 1


@dataclass
class PagedKVCache:
    clock: Clock
    block_size: int
    num_blocks: int
    kv_bytes_per_token: int
    c2g_bandwidth: float  # bytes per second
    # None: admission reserves the whole prompt. An int: admission reserves the
    # prefix hit plus this many prompt tokens, and the rest of the prompt grows
    # chunk by chunk in allocate (vLLM v1 style; out-of-memory during prefill).
    prompt_chunk_tokens: int | None = None
    stats: KVStats = field(default_factory=KVStats)
    cpu_tier: CpuTier | None = None  # pass one tier to several caches to share host memory (each keeps its own link)
    # Probability that an admission finds none of its CPU-only prefix (it is recomputed and
    # written back), so the CPU token hit rate is about 1 - cpu_miss_rate. Drawn once per
    # (request, admission), deterministic in cpu_miss_seed.
    cpu_miss_rate: float = 0.0
    cpu_miss_seed: int = 0

    def __post_init__(self) -> None:
        self._free_blocks = [KVCacheBlock(idx=i) for i in range(self.num_blocks)]
        self._cached: dict = {}                           # hash -> block (GPU prefix cache)
        self._evictable: OrderedDict = OrderedDict()      # block idx -> block, LRU first
        self._cpu = CpuTier(self.clock) if self.cpu_tier is None else self.cpu_tier
        self._c2g_link = Link(self.clock, self.c2g_bandwidth)

    # ---- queries -------------------------------------------------------
    @property
    def n_available(self) -> int:
        """Blocks a new allocation can take: free plus evictable."""
        return len(self._free_blocks) + len(self._evictable)

    def n_blocks_for(self, n_tokens: int) -> int:
        return math.ceil(n_tokens / self.block_size)

    def prefix_hit(self, inst: RequestInstance) -> tuple[int, int]:
        """(GPU, GPU-or-CPU) prefix hit in blocks for this request's sequence."""
        hashes = inst.hashes(self.block_size)
        gpu = 0
        while gpu < len(hashes) and hashes[gpu] in self._cached:
            gpu += 1
        cpu = gpu
        while cpu < len(hashes) and hashes[cpu] in self._cpu:
            cpu += 1
        return gpu, cpu

    def freeable(self, insts) -> int:
        """Blocks that become available if all of insts are freed (shared blocks counted once)."""
        drop: dict[int, int] = {}
        for inst in insts:
            for b in inst.blocks:
                drop[b.idx] = drop.get(b.idx, 0) + 1
        blocks = {b.idx: b for inst in insts for b in inst.blocks}
        return sum(1 for idx, n in drop.items() if blocks[idx].reference_cnt == n)

    # ---- mutations -----------------------------------------------------
    def _take(self, n: int) -> list[KVCacheBlock]:
        assert n <= self.n_available
        taken = []
        for _ in range(n):
            if self._free_blocks:
                block = self._free_blocks.pop()
            else:
                _, block = self._evictable.popitem(last=False)
                if self._cached.get(block._hash) is block:
                    del self._cached[block._hash]
                block._hash = None
            assert block.reference_cnt == 0
            block.reference_cnt = 1
            taken.append(block)
        return taken

    def _admission_plan(self, inst: RequestInstance):
        context = inst.resume_context_len()
        max_hit_blocks = (context - 1) // self.block_size  # leave the last prompt token to compute
        gpu, cpu = self.prefix_hit(inst)
        gpu, cpu = min(gpu, max_hit_blocks), min(cpu, max_hit_blocks)
        if cpu > gpu and self._cpu_lost(inst):
            cpu = gpu
        hashes = inst.hashes(self.block_size)
        hit_blocks = [self._cached[h] for h in hashes[:gpu]]
        reclaimed = sum(1 for b in hit_blocks if b.reference_cnt == 0)
        reserve = context if self.prompt_chunk_tokens is None else \
            min(context, cpu * self.block_size + self.prompt_chunk_tokens)
        n_new = self.n_blocks_for(reserve) - gpu
        return context, gpu, cpu, hit_blocks, reclaimed, n_new

    def _cpu_lost(self, inst: RequestInstance) -> bool:
        if not self.cpu_miss_rate:
            return False
        draw = random.Random(hash((self.cpu_miss_seed, inst._id, inst.n_preemptions))).random()
        return draw < self.cpu_miss_rate

    def admission_shortfall(self, inst: RequestInstance) -> int:
        """Blocks missing to admit inst now (<= 0: it fits)."""
        _, _, _, _, reclaimed, n_new = self._admission_plan(inst)
        return n_new - (self.n_available - reclaimed)

    def try_admit(self, inst: RequestInstance) -> tuple[bool, int, int]:
        """All-or-nothing: reuse the cached prefix and allocate the reserved prompt blocks.

        Returns (admitted, hit_tokens, tokens_to_load_from_cpu). The caller
        records the hit with inst.admit() and issues the load with load().
        """
        assert not inst.blocks
        context, gpu, cpu, hit_blocks, reclaimed, n_new = self._admission_plan(inst)
        if n_new > self.n_available - reclaimed:
            return False, 0, 0
        for b in hit_blocks:
            if b.reference_cnt == 0:
                del self._evictable[b.idx]
            b.reference_cnt += 1
        inst.blocks = hit_blocks + self._take(n_new)
        inst.n_registered_blocks = gpu
        self.stats.admitted_tokens += context
        self.stats.gpu_hit_tokens += gpu * self.block_size
        self.stats.cpu_hit_tokens += (cpu - gpu) * self.block_size
        hashes = inst.hashes(self.block_size)
        ever, max_hit = cpu, (context - 1) // self.block_size  # computed-before prefix, as far as it can hit
        while ever < max_hit and hashes[ever] in self._cpu.ever:
            ever += 1
        missed = (ever - cpu) * self.block_size
        self.stats.cpu_missed_tokens += missed
        self.stats.new_tokens += context - ever * self.block_size
        self._cpu.touch(hashes[:cpu])
        self._cpu.admissions.append((self.clock.now, context, gpu * self.block_size,
                                     (cpu - gpu) * self.block_size, missed, cpu * self.block_size))
        return True, cpu * self.block_size, (cpu - gpu) * self.block_size

    def load(self, n_tokens: int) -> float:
        """Queue a CPU->GPU transfer; returns its finish time."""
        size = n_tokens * self.kv_bytes_per_token
        self.stats.loaded_bytes += size
        return self._c2g_link.add_req(size)

    def grow(self, inst: RequestInstance, n_tokens: int) -> bool:
        """All-or-nothing: make inst hold enough blocks for n_tokens of its sequence."""
        n_new = self.n_blocks_for(n_tokens) - len(inst.blocks)
        if n_new <= 0:
            return True
        if n_new > self.n_available:
            return False
        inst.blocks.extend(self._take(n_new))
        return True

    def commit(self, inst: RequestInstance) -> None:
        """Publish newly completed full blocks to the GPU prefix cache and the CPU tier."""
        hashes = inst.hashes(self.block_size)
        full = min(inst.n_completed_tokens // self.block_size, len(hashes), len(inst.blocks))
        owner = id(inst.req.segment) if inst.req.segment is not None else None
        for i in range(inst.n_registered_blocks, full):
            block, h = inst.blocks[i], hashes[i]
            self._cpu.write(h, hashes[i - 1] if i else None, owner)  # write-through
            if h not in self._cached:
                block._hash = h
                self._cached[h] = block
        inst.n_registered_blocks = max(inst.n_registered_blocks, full)

    def free(self, inst: RequestInstance) -> None:
        """Drop the request's references; tail blocks become evictable first."""
        for block in reversed(inst.blocks):
            block.reference_cnt -= 1
            assert block.reference_cnt >= 0
            if block.reference_cnt == 0:
                if block._hash is not None and self._cached.get(block._hash) is block:
                    self._evictable[block.idx] = block
                else:
                    block._hash = None
                    self._free_blocks.append(block)
        inst.blocks = []


@dataclass
class Admission:
    admitted: list[RID]             # KV ready now
    admitted_pending_kv: list[RID]  # waiting for a CPU->GPU load
    ready_at: float                 # shared ready time of admitted_pending_kv
    preempted: list[RID]            # running requests preempted to make room


@dataclass
class Allocation:
    batch: Batch
    preempted: list[RID]


class MemManager(ABC):
    """Memory policy. Subclasses decide admission order and preemption victims.

    Contract (checked by the main loop):
    * admit() may only admit waiting requests and preempt running ones; every
      admitted request holds the blocks of its prompt (mem.try_admit).
    * allocate() returns a subset of the proposal (token counts may shrink);
      every kept request holds blocks for its scheduled tokens; victims are
      running requests, freed with mem.free, and are not in the batch.
    """

    def __init__(self, mem: PagedKVCache, perf_model: PerfModel):
        self.mem = mem
        self.perf_model = perf_model

    def admit(self, waiting: Mapping[RID, RequestInstance],
              running: Mapping[RID, RequestInstance]) -> Admission:
        admitted, preempted = self._admit(waiting, running)
        now, ready, loading = self.mem.clock.now, [], []
        ready_at = now
        for rid, (hit, load) in admitted.items():
            waiting[rid].admit(now, hit)
            if load:
                ready_at = self.mem.load(load)  # links are FIFO: the last load finishes last
                loading.append(rid)
            else:
                ready.append(rid)
        return Admission(ready, loading, ready_at, preempted)

    @abstractmethod
    def _admit(self, waiting: Mapping[RID, RequestInstance],
               running: Mapping[RID, RequestInstance]) -> tuple[dict[RID, tuple[int, int]], list[RID]]:
        """Return ({rid: (hit_tokens, load_tokens)} from mem.try_admit, preempted running rids)."""

    @abstractmethod
    def allocate(self, batch: Batch, running: Mapping[RID, RequestInstance]) -> Allocation:
        ...

    def free(self, req: RequestInstance):
        self.mem.free(req)
