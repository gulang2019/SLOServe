"""Native VTC queue plus its router's prefill/decode/merge lifecycle."""

import math
import sys
from types import SimpleNamespace as NS

from .base import Scheduler
from ._native import SourceLoader
from ..struct import Batch


class VTCScheduler(Scheduler):
    def __init__(self, clock, *, batch_max_tokens=4096, running_max_req_size=256,
                 max_wait_tokens=10, fair_weights=None, input_price=1,
                 output_price=2, cost_func="linear"):
        super().__init__(clock)
        if batch_max_tokens < 1 or running_max_req_size < 1 or max_wait_tokens < 0:
            raise ValueError("Invalid VTC batch limits")
        if cost_func not in {"linear", "profile"}:
            raise ValueError("VTC cost_func must be linear or profile")
        self.weights = dict(fair_weights or {})
        if any(not math.isfinite(w) or w <= 0 for w in self.weights.values()):
            raise ValueError("Fairness weights must be finite and positive")
        self.loader = SourceLoader(clock)
        imports = self.loader.imports
        root = "3rdparty/VTC/slora/server"
        imports["slora.server.sampling_params"] = self.loader.load(f"{root}/sampling_params.py")
        self.io = self.loader.load(f"{root}/io_struct.py", package="slora.server")
        imports["slora.server.io_struct"] = self.io
        imports["slora.utils.infer_utils"] = NS(calculate_time=lambda **_: lambda f: f)
        imports["slora.server.router.req_queue"] = self.loader.load(
            f"{root}/router/req_queue.py", package="slora.server.router")
        module = self.loader.load(f"{root}/router/vtc_req_queue.py", package="slora.server.router")
        self.native = module.VTCReqQueue(sys.maxsize, batch_max_tokens,
                                        running_max_req_size, [], [], cost_func,
                                        input_price=input_price, output_price=output_price)
        self.current = None
        self._executing = None
        self._prefill = False
        self._wait_tokens = 0
        self.max_wait_tokens = max_wait_tokens
        self.ranks = {}

    def _add_request(self, req_id, req):
        uncached = req.context_len - (req.cached_len or 0)
        if uncached > self.native.batch_max_tokens:
            raise ValueError("VTC does not chunk prefills; increase batch_max_tokens to fit the uncached prompt")
        client = req.client_id
        self.native.fairw[client] = self.weights.get(client, 1)
        self.ranks[client] = 0  # No adapter-weight memory is modeled.
        params = self.loader.imports["slora.server.sampling_params"].SamplingParams(
            max_new_tokens=req.output_len, ignore_eos=True, stop_sequences=[])
        native_req = self.io.Req(client, req_id, [0] * uncached, params)
        self.native.append(native_req)

    def _schedule(self):
        self._executing = None
        if self.current is None or self._wait_tokens >= self.max_wait_tokens:
            self._executing = self.native.generate_new_batch(self.current, self.ranks)
        if self._executing is not None:
            self._prefill = True
            return Batch([(r.request_id, r.input_len) for r in self._executing.reqs])
        self._prefill = False
        self._executing = self.current
        return Batch([(r.request_id, 1) for r in self.current.reqs] if self.current else [])

    def _on_batch_complete(self, batch, start, end):
        for req in self._executing.reqs:
            req.output_ids.append(0)
        # Charge each emitted output exactly once, including first/final tokens.
        self.native.update_counter(self._executing)
        self._executing.mark_finished_req(-1)
        self._executing.filter_finished()
        if self._prefill:
            if self.current is None:
                self.current = self._executing
            else:
                self.current.merge(self._executing)
            self._wait_tokens = 0
        else:
            self._wait_tokens += 1
        if self.current.is_clear():
            self.current = None
        self._executing = None
