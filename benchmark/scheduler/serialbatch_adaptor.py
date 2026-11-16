"""Serial-batch chain planner (csrc/main.cc, arXiv:2503.23273) minimizing maximum lateness."""

import importlib.machinery
import importlib.util
import math
from pathlib import Path
import sys

from .base import Scheduler
from ..struct import Batch

CSRC = Path(__file__).resolve().parent / "csrc"
COEFFICIENT_NAMES = ("a", "b", "d", "e", "f", "g")


def load_cpp():
    if "serial_batch_C" in sys.modules:
        return sys.modules["serial_batch_C"]
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = CSRC / f"serial_batch_C{suffix}"
        if path.exists():
            spec = importlib.util.spec_from_file_location("serial_batch_C", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules["serial_batch_C"] = module
            return module
    raise ImportError("Build serial_batch_C for this interpreter: "
                      "cd benchmark/scheduler/csrc && python setup.py build_ext --inplace")


class SerialBatchScheduler(Scheduler):
    """Plans every active request as a prefill job followed by decode jobs.

    The plan is reused until a request arrives, a request leaves the plan, or
    the plan runs out. The paper's model has no batch capacity; a batch that
    exceeds max_batch_tokens or max_num_seqs keeps its most urgent jobs.
    """

    def __init__(self, clock, *, coefficients, horizon=16, lmax_target=-math.inf,
                 max_batch_tokens=None, max_num_seqs=None, output_len_pred=128, oracle=False):
        super().__init__(clock)
        self.coefficients = [float(coefficients[name]) for name in COEFFICIENT_NAMES]
        if not all(math.isfinite(x) for x in self.coefficients):
            raise ValueError("coefficients must be finite")
        if output_len_pred < 1 or math.isnan(lmax_target):
            raise ValueError("Output-length prediction must be positive and lmax_target a number")
        self.cpp = load_cpp()
        self.horizon = horizon  # jobs planned per request; <= 0 plans whole requests
        self.lmax_target = lmax_target
        self.max_batch_tokens = max_batch_tokens
        self.max_num_seqs = max_num_seqs
        self.output_len_pred = output_len_pred
        self.oracle = oracle
        self.last_lmax = -math.inf
        self.n_plans = 0
        self.n_capped = 0
        self._plan = []

    def _add_request(self, req_id, req):
        self._plan = []

    def _replan(self):
        rows = []
        for req_id, progress in self._requests.items():
            req = progress.request
            predicted = req.output_len if self.oracle else (req.predicted_output_len or self.output_len_pred)
            predicted = max(predicted, progress.generated + 1)
            rows.append((req_id, progress.computed, req.context_len,
                         req.context_len + predicted - 1, req.arrival + req.ttft, req.tpot,
                         self.horizon))
        plan, self.last_lmax = self.cpp.schedule(rows, self.coefficients, self.clock.now, self.lmax_target)
        self.n_plans += 1
        # A request's planned chain ends where its horizon or predicted length
        # does; keep the plan only up to the first batch where that happens.
        last = {}
        for index, batch in enumerate(plan):
            for req_id in batch:
                last[req_id] = index
        self._plan = plan[:min(last.values()) + 1]

    def _schedule(self):
        if not self._plan or any(req_id not in self._requests for req_id in self._plan[0]):
            self._replan()
        work = sorted(self._plan.pop(0).items(), key=lambda item: (self._next_deadline(item[0]), item[0]))
        kept, tokens = [], 0
        for req_id, n in work:
            if kept and ((self.max_num_seqs and len(kept) >= self.max_num_seqs) or
                         (self.max_batch_tokens and tokens + n > self.max_batch_tokens)):
                continue
            kept.append((req_id, n))
            tokens += n
        if len(kept) < len(work):
            self.n_capped += 1
            self._plan = []  # The rest of the plan assumed the whole batch ran.
        return Batch(kept)

    def _next_deadline(self, req_id):
        progress = self._requests[req_id]
        req = progress.request
        return req.arrival + req.ttft + progress.generated * req.tpot

    def _on_batch_complete(self, batch, start, end):
        pass  # The common lifecycle updates the snapshot's computed counts.
