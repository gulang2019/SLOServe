"""SLOPacker's production batch planning (C++ feasibility check), with admission disabled."""

import importlib.machinery
import importlib
import importlib.util
import math
import sys

from .base import Scheduler
from ._native import ROOT
from ..struct import Batch


def load_cpp():
    if "SLOsServe_C" in sys.modules:
        return sys.modules["SLOsServe_C"]
    if importlib.util.find_spec("SLOsServe_C") is not None:
        return importlib.import_module("SLOsServe_C")
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = ROOT / "csrc" / f"SLOsServe_C{suffix}"
        if path.exists():
            spec = importlib.util.spec_from_file_location("SLOsServe_C", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules["SLOsServe_C"] = module
            return module
    raise ImportError("Build SLOsServe_C for this interpreter: cd csrc && python setup.py build_ext --inplace")


_UNLIMITED_BLOCKS = (2**31 - 1) // 16  # C++ multiplies by the 16-token block size


class SLOPackerScheduler(Scheduler):
    def __init__(self, clock, *, hardware_params, max_batch_tokens=4096, max_num_seqs=256,
                 output_len_pred=128, oracle=False):
        super().__init__(clock)
        if len(hardware_params) != 5 or not all(math.isfinite(x) for x in hardware_params) or hardware_params[0] <= 0:
            raise ValueError("hardware_params must contain five finite coefficients with a positive token coefficient")
        if max_batch_tokens < 1 or max_num_seqs < 1 or output_len_pred < 1:
            raise ValueError("Batch size and output-length prediction must be positive")
        self.cpp = load_cpp()
        self.native = self.cpp.AdmCtrlScheduler("edf_sim", 16, False, False)
        self.hardware_params = list(hardware_params)
        self.max_batch_tokens = max_batch_tokens
        self.max_num_seqs = max_num_seqs
        self.output_len_pred = output_len_pred
        self.oracle = oracle
        self.last_feasible = True
        self._planner_tpot = None
        self._known_tpots = set()

    def _add_request(self, req_id, req):
        self._known_tpots.add(req.tpot)

    def _schedule(self):
        # The C++ feasibility check supports one TPOT class; like production,
        # plan with the tightest TPOT seen.
        tpot = min(self._known_tpots)
        if tpot != self._planner_tpot:
            self.native.set_ar_planner([tpot], self.hardware_params, False, self.max_batch_tokens)
            self._planner_tpot = tpot
        now = self.clock.now
        native_requests = []
        for req_id, progress in self._requests.items():
            req = progress.request
            predicted = req.output_len if self.oracle else (req.predicted_output_len or self.output_len_pred)
            predicted = max(predicted, progress.generated + 1)
            native_requests.append(self.cpp.Request(
                id=str(req_id), is_new_req=False, ddl=req.arrival + req.ttft - now,
                input_length=req.context_len, n_computed_tokens=progress.computed,
                max_tokens=predicted, profit=1.0, mem=0, tpot_idx=0,
                prefill_mem=0, arrival_time=0.0))
        # Mirror production BatchPlanner._refresh_fast (SLOsServe/router/adm_ctrl.py):
        # the C++ EDF simulation decides feasibility; the batch is then composed
        # in EDF order under a time budget that accounts for requests and context.
        feasible, accepted = self.native.adm_ctrl(native_requests, _UNLIMITED_BLOCKS, 0.0)
        self.last_feasible = bool(feasible) and all(accepted)
        entries = sorted((self._next_deadline(req_id), req_id) for req_id in self._requests)
        work = []
        if self.last_feasible:
            # Just-in-time: the batch ends at the earliest next-token deadline.
            budget = max(0.0, entries[0][0] - now)
            work = self._fill(entries, min(self.max_batch_tokens, self._tokens_within(budget, 1, 0)), budget)
        if not work:
            # Recovery: SLOs cannot all be met, so drain a full batch in EDF order.
            k_tokens, k_requests, _, k_steps, intercept = self.hardware_params
            budget = intercept + k_steps + k_requests + k_tokens * self.max_batch_tokens
            work = self._fill(entries, self.max_batch_tokens, budget)
        return Batch(work)

    def _tokens_within(self, budget, num_requests, past_tokens):
        k_tokens, k_requests, k_past, k_steps, intercept = self.hardware_params
        return int((budget - intercept - k_steps - k_requests * num_requests
                    - k_past * past_tokens) / k_tokens)

    def _fill(self, entries, batch_size, budget):
        work, scheduled, past = [], 0, 0
        for _, req_id in entries:
            if len(work) >= self.max_num_seqs:
                break
            progress = self._requests[req_id]
            past += progress.computed
            remaining = min(batch_size, self._tokens_within(budget, len(work) + 1, past)) - scheduled
            if remaining <= 0:
                break
            n = min(remaining, max(1, progress.request.context_len - progress.computed))
            work.append((req_id, n))
            scheduled += n
        return work

    def _next_deadline(self, req_id):
        progress = self._requests[req_id]
        req = progress.request
        return req.arrival + req.ttft + progress.generated * req.tpot

    def _on_batch_complete(self, batch, start, end):
        pass  # The common lifecycle updates the snapshot's computed counts.
