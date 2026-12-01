"""Paged KV cache mechanism and the memory-policy contract.

Mechanism (PagedKVCache): fixed GPU blocks; a prefix cache keyed by chained
block hashes (equal hash => equal prefix, as in vLLM v1); freed blocks keep
their hash and sit in an LRU queue until evicted. The CPU tier is infinite:
every full block is written through to it, so a GPU miss on a block computed
before is a CPU hit that costs a transfer over the CPU->GPU link.

Policy (MemManager subclasses): decide which waiting requests are admitted
and which running requests are preempted. Policies call the mechanism only.
"""

import math
from abc import ABC, abstractmethod
from collections import OrderedDict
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
    loaded_bytes: int = 0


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
    cpu_tier: set | None = None  # pass one set to several caches to share the host tier (each keeps its own link)

    def __post_init__(self) -> None:
        self._free_blocks = [KVCacheBlock(idx=i) for i in range(self.num_blocks)]
        self._cached: dict = {}                           # hash -> block (GPU prefix cache)
        self._evictable: OrderedDict = OrderedDict()      # block idx -> block, LRU first
        self._cpu: set = set() if self.cpu_tier is None else self.cpu_tier  # hashes in host memory (infinite)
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
        hashes = inst.hashes(self.block_size)
        hit_blocks = [self._cached[h] for h in hashes[:gpu]]
        reclaimed = sum(1 for b in hit_blocks if b.reference_cnt == 0)
        reserve = context if self.prompt_chunk_tokens is None else \
            min(context, cpu * self.block_size + self.prompt_chunk_tokens)
        n_new = self.n_blocks_for(reserve) - gpu
        return context, gpu, cpu, hit_blocks, reclaimed, n_new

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
        for i in range(inst.n_registered_blocks, full):
            block, h = inst.blocks[i], hashes[i]
            self._cpu.add(h)  # write-through; host memory is infinite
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
