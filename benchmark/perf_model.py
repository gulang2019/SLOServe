"""Batch latency in seconds: a + sum(g + b*c + d*p + e*c*p + f*c*c)."""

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
        if not all(math.isfinite(value) for value in self.coefficients.values()):
            raise ValueError('Performance coefficients must be finite')

    def __call__(self, batch: list[tuple[int, int]]) -> float:
        """Evaluate (past tokens, currently scheduled tokens); empty work is zero."""
        if not batch:
            return 0.0
        a, b, d, e, f, g = (self.coefficients[name] for name in COEFFICIENT_NAMES)
        terms = []
        for past, current in batch:
            if not isinstance(past, Integral) or not isinstance(current, Integral) or past < 0 or current < 1:
                raise ValueError('Each scheduled request needs integer past >= 0 and current > 0')
            past, current = int(past), int(current)
            terms.append(g + b * current + d * past + e * current * past + f * current * current)
        elapsed = a + math.fsum(terms)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('Predicted batch time must be finite and positive')
        return elapsed

    def to_legacy_hardware_params(self):
        """Convert a linear profile to the native C++ planner's parameter order."""
        a, b, d, e, f, g = (self.coefficients[name] for name in COEFFICIENT_NAMES)
        if e or f:
            raise ValueError('Set scheduler_kwargs.hardware_params explicitly for nonlinear simulation; the C++ predictor is linear')
        return [b, g, d, 0.0, a]
