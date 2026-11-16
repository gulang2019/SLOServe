"""Load checked-in scheduler code without importing a GPU serving framework.

Each adapter has its own dependency map and virtual time module. Nothing is
installed as sarathi/vllm/slora in sys.modules, and real time is never patched.
"""

import builtins
import importlib.util
import itertools
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
_module_ids = itertools.count()


class VirtualTime:
    def __init__(self, clock):
        self.clock = clock

    def time(self): return self.clock.now
    def monotonic(self): return self.clock.now
    def perf_counter(self): return self.clock.now


class SourceLoader:
    def __init__(self, clock):
        self.imports = {"time": VirtualTime(clock)}

    def load(self, relative_path, *, package=""):
        path = ROOT / relative_path
        name = f"benchmark.scheduler._native_source_{next(_module_ids)}"
        module = ModuleType(name)
        module.__file__ = str(path)
        module.__package__ = package

        def import_module(name, globals=None, locals=None, fromlist=(), level=0):
            if level:
                name = importlib.util.resolve_name("." * level + name, globals["__package__"])
            if name in self.imports:
                return self.imports[name]
            if name.split(".")[0] in {"sarathi", "vllm", "jitserve", "slora"}:
                raise ImportError(f"Unmapped native scheduler dependency: {name}")
            return builtins.__import__(name, globals, locals, fromlist, 0)

        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": import_module}
        # Dataclasses resolve annotations through sys.modules while declaring
        # classes. Do not retain entire adapter runtimes globally afterwards.
        sys.modules[name] = module
        try:
            exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        finally:
            sys.modules.pop(name, None)
        return module


LOGGER = SimpleNamespace(init_logger=logging.getLogger)


class InfiniteBlockManager:
    """Allocation bookkeeping only: no memory pressure or transfer costs."""

    num_total_gpu_blocks = sys.maxsize
    num_total_cpu_blocks = sys.maxsize
    cpu_watermarks = 0.01

    def __init__(self, *args, block_size=16, **kwargs):
        self.block_size = block_size
        self.block_tables = {}
        self.gpu_allocator = self

    def allocate(self, seq):
        self.block_tables[getattr(seq, "seq_id", id(seq))] = True

    def free(self, seq):
        self.block_tables.pop(getattr(seq, "seq_id", id(seq)), None)

    def is_allocated(self, seq): return seq.seq_id in self.block_tables
    def can_allocate(self, *args, **kwargs): return True
    def can_append_slot(self, *args): return True
    def append_slot(self, *args): pass
    def get_num_free_blocks(self): return sys.maxsize
    def get_num_used_gpu_blocks(self): return len(self.block_tables)
    def get_num_free_cpu_blocks(self): return sys.maxsize
    def get_max_gpu_num_blocks_number(self): return sys.maxsize
