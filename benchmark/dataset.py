"""Numeric workload loading from the existing assets/datasets pickles."""

import math
from numbers import Integral
from pathlib import Path
import pickle

from .struct import Request


DATASET_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'datasets'


class _Record:
    pass


class _LengthRecord(_Record):
    pass


class _SliceComplete(Exception):
    pass


class _DatasetReader(pickle._Unpickler):
    """Discard text and stop bounded slices at pickle's list-chunk boundaries.

    The Python unpickler exposes its memo so discarded text is also released
    from pickle's own references. Only this reader's dispatch table is changed.
    """

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, stream, limit=None):
        super().__init__(stream)
        self.limit = limit
        self.requests = None
        self._memo_start = 0

    def find_class(self, module, name):
        if module == 'Dataset.dataset':
            if name == 'Request':
                return _LengthRecord
            if name in {'Requests', 'ArrivalTimes'}:
                return _Record
        raise pickle.UnpicklingError(f'Unsupported dataset type: {module}.{name}')

    def load_empty_list(self):
        is_requests = self.requests is None and self.stack and self.stack[-1] == 'requests'
        super().load_empty_list()
        if is_requests:
            self.requests = self.stack[-1]

    def _check_limit(self):
        if self.limit is not None and self.stack[-1] is self.requests and len(self.requests) >= self.limit:
            raise _SliceComplete

    def load_append(self):
        super().load_append()
        self._check_limit()

    def load_appends(self):
        super().load_appends()
        self._check_limit()

    def load_build(self):
        if not isinstance(self.stack[-2], _LengthRecord):
            return super().load_build()
        state = self.stack[-1]
        payloads = [state.pop(key) for key in ('prompt', 'thinking', 'answer') if key in state]
        discarded = {id(value) for value in payloads if isinstance(value, (list, tuple, dict, bytes))}
        super().load_build()
        for index in range(self._memo_start, len(self.memo)):
            value = self.memo[index]
            if id(value) in discarded or (isinstance(value, str) and len(value) > 128):
                self.memo[index] = None
        self._memo_start = len(self.memo)

    dispatch[pickle.EMPTY_LIST[0]] = load_empty_list
    dispatch[pickle.APPEND[0]] = load_append
    dispatch[pickle.APPENDS[0]] = load_appends
    dispatch[pickle.BUILD[0]] = load_build


def _read_lengths(path, limit):
    with path.open('rb') as stream:
        reader = _DatasetReader(stream, limit=limit)
        try:
            reader.load()
        except _SliceComplete:
            pass
        if reader.requests is None:
            raise ValueError(f'No request list in {path}')
        return reader.requests


def load_dataset(length_pattern: str, arrival_pattern: str,
                 request_range: tuple[int, int] | None = None,
                 *, perf_model,
                 ttft_scale: float = 5.0, tpot: float = 0.05,
                 dataset_dir: str | Path = DATASET_DIR,
                 max_requests: int | None = None) -> list[Request]:
    """Select paired [start, end) requests, preserving arrival intervals.

    None selects the common available prefix. Timestamps are rebased to zero.
    TTFT is ttft_scale times the isolated uncached prefill latency, in seconds.
    """
    if not all(math.isfinite(v) and v > 0 for v in (ttft_scale, tpot)):
        raise ValueError('ttft_scale and tpot must be finite and positive')
    if max_requests is not None and (request_range is not None or not isinstance(max_requests, Integral) or max_requests < 1):
        raise ValueError('max_requests must be positive and cannot be combined with request_range')
    root = Path(dataset_dir)
    with (root / f'{arrival_pattern}.arrival.pkl').open('rb') as stream:
        arrivals = _DatasetReader(stream).load().arrival_times
    if request_range is None:
        start, end = 0, len(arrivals)
        if max_requests is not None:
            end = min(end, max_requests)
    else:
        if len(request_range) != 2 or not all(isinstance(v, Integral) for v in request_range):
            raise ValueError('request_range must contain two integer indices')
        start, end = request_range
        if not 0 <= start <= end <= len(arrivals):
            raise ValueError('request_range is outside the arrival trace')
    if start == end:
        return []
    lengths = _read_lengths(root / f'{length_pattern}.requests.pkl', end)
    if request_range is not None and end > len(lengths):
        raise ValueError('request_range is outside the length trace')
    end = min(end, len(lengths))
    times = [float(t) for t in arrivals[start:end]]
    if not all(math.isfinite(t) for t in times) or any(a > b for a, b in zip(times, times[1:])):
        raise ValueError('Arrival timestamps must be finite and nondecreasing')
    result = []
    for index in range(start, end):
        row = lengths[index]
        context = row.input_length
        cached = getattr(row, 'cached_length', 0) or 0
        output = row.output_length
        if length_pattern == 'deepseek-r1':
            output += getattr(row, 'thinking_length', 0) or 0
        if not all(isinstance(v, Integral) for v in (context, cached, output)) or not (context > 0 and output > 0 and 0 <= cached < context):
            raise ValueError(f'Invalid token lengths in {length_pattern} at index {index}')
        context, cached, output = int(context), int(cached), int(output)
        ttft = ttft_scale * perf_model([(cached, context - cached)])
        if not math.isfinite(ttft) or ttft <= 0:
            raise ValueError(f'Invalid prefill latency at index {index}')
        result.append(Request(
            arrival=times[index - start] - times[0],
            cached_len=cached, context_len=context, output_len=output,
            thinking_len=getattr(row, 'thinking_length', 0) or 0,
            ttft=ttft, tpot=tpot, client_id=getattr(row, 'client_id', 0),
        ))
    return result
