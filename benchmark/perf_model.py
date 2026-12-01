"""Batch latency in seconds: a + sum(g + b*c + d*p + e*c*p + f*c*c).

Optional profile fields (measured profiles, benchmark/profiling/):
  h             cost per cached token of a prefill request (c > 1); decode
                requests (c == 1) keep d. Defaults to d.
  split_mixed   a batch with both prefill and decode requests runs as two passes
                (prefill pass + decode pass), each paying a. Defaults to false.
"""

import json
import math
from numbers import Integral
from pathlib import Path


PROFILE_PATH = Path(__file__).with_suffix('.json')
COEFFICIENT_NAMES = ('a', 'b', 'd', 'e', 'f', 'g')


class PerfModel:
    """Load model/task coefficients from benchmark/perf_model.json.

    Hardware and parallel_config are experiment labels; the imported profiles
    do not contain calibration metadata for these dimensions.
    """

    def __init__(self, hardware: str, model: str, parallel_config: str, *,
                 task='default', profile_path=PROFILE_PATH):
        self.hardware = hardware
        self.model = model
        self.parallel_config = parallel_config
        self.task = task
        with Path(profile_path).open() as stream:
            profiles = json.load(stream)
        tasks = profiles.get(model, profiles['default'])
        profile = tasks.get(task, tasks['default'])
        self.coefficients = {name: float(profile[name]) for name in COEFFICIENT_NAMES}
        self.h = float(profile.get('h', self.coefficients['d']))
        self.split_mixed = bool(profile.get('split_mixed', False))
        self.source = profile.get('source')
        if not all(math.isfinite(value) for value in [*self.coefficients.values(), self.h]):
            raise ValueError('Performance coefficients must be finite')

    def __call__(self, batch: list[tuple[int, int]]) -> float:
        """Evaluate (past tokens, currently scheduled tokens); empty work is zero."""
        if not batch:
            return 0.0
        a, b, d, e, f, g = (self.coefficients[name] for name in COEFFICIENT_NAMES)
        terms, kinds = [], set()
        for past, current in batch:
            if not isinstance(past, Integral) or not isinstance(current, Integral) or past < 0 or current < 1:
                raise ValueError('Each scheduled request needs integer past >= 0 and current > 0')
            past, current = int(past), int(current)
            per_cached = d if current == 1 else self.h
            kinds.add(current == 1)
            terms.append(g + b * current + per_cached * past + e * current * past + f * current * current)
        passes = 2 if self.split_mixed and len(kinds) == 2 else 1
        elapsed = a * passes + math.fsum(terms)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('Predicted batch time must be finite and positive')
        return elapsed

    def to_legacy_hardware_params(self):
        """Convert a linear profile to the native C++ planner's parameter order."""
        a, b, d, e, f, g = (self.coefficients[name] for name in COEFFICIENT_NAMES)
        if e or f:
            raise ValueError('Set scheduler_kwargs.hardware_params explicitly for nonlinear simulation; the C++ predictor is linear')
        return [b, g, d, 0.0, a]
