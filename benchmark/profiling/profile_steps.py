"""Profile per-step GPU time of a dense model for the simulator's performance model.

Drives SGLang's ModelRunner directly (like sglang.bench_one_batch) with dummy
weights. Attention cost does not depend on KV contents, so cached context is
*allocated* (zeroed KV slots handed to requests as a prefix-cache hit) instead
of being prefilled; only the measured work is computed. Measurements:

  decode   B requests at context C each, one token per step (CUDA graphs as served).
           Every request gets its own KV: requests sharing one prefix read it from
           L2 cache and look several times cheaper (measured on a 4090), so only
           points whose total context fits in the KV pool are profiled - which
           are also the only batch states a real server can be in.
  prefill  one request extending n new tokens on top of p cached tokens
  mixed    decode requests at different contexts in one batch (additivity check)
  extend   one prefill chunk together with B single-token requests in one forward

Each result is one JSON line with the measured latency and the full setup.

  python benchmark/profiling/profile_steps.py --model-path Qwen/Qwen2.5-7B-Instruct-1M \
      --out benchmark/profiling/results/<name>.jsonl --grid full
"""

import argparse
import dataclasses
import json
import platform
import statistics
import time
import traceback

import torch

from sglang.bench_one_batch import load_model
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs

K = 1024
CONTEXTS = [1 * K, 4 * K, 16 * K, 32 * K, 64 * K, 128 * K, 256 * K, 512 * K, 1_000_000]
BATCHES = [1, 2, 4, 8, 16, 32, 64]
CHUNKS = [512, 2048, 8192]
PREFIXES = [0, 4 * K, 16 * K, 64 * K, 128 * K, 256 * K, 512 * K, 1_000_000]
DECODE_STEPS, DECODE_WARMUP, PREFILL_REPEATS = 14, 4, 3


class Profiler:
    def __init__(self, server_args):
        self.server_args = server_args
        initialize_moe_config(server_args)
        initialize_fp8_gemm_config(server_args)
        self.runner, _ = load_model(server_args, PortArgs.init_new(server_args), 0, 0)
        self.mr = self.runner.torch_runner
        self.capacity = self.mr.max_total_num_tokens
        self.rid = 0

    # ---- helpers -------------------------------------------------------
    def _req(self, prefix_idx, n_new, max_new_tokens):
        self.rid += 1
        ids = [7] * (len(prefix_idx) + n_new)
        req = Req(rid=str(self.rid), origin_input_text='', origin_input_ids=ids,
                  sampling_params=SamplingParams(temperature=0, max_new_tokens=max_new_tokens))
        req.fill_ids = req.origin_input_ids
        req.prefix_indices = prefix_idx
        req.logprob_start_len = -1
        req.set_extend_input_len(len(req.fill_ids) - len(prefix_idx))
        return req

    def _alloc(self, n):
        if n == 0:
            return torch.empty((0,), dtype=torch.int64, device=self.mr.device)
        idx = self.mr.token_to_kv_pool_allocator.alloc(n)
        if idx is None:
            raise MemoryError(f'cannot allocate {n} KV slots')
        return idx.to(torch.int64)

    def _timed(self, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return time.perf_counter() - t0, out

    def _prefixes(self, contexts):
        """Distinct KV slots for each request's cached context."""
        return [self._alloc(c) for c in contexts]

    # ---- measurements --------------------------------------------------
    def decode(self, contexts):
        self.runner.clear()
        prefixes = self._prefixes(contexts)
        reqs = [self._req(p, 1, DECODE_STEPS + 4) for p in prefixes]
        _, (next_ids, _, batch) = self._timed(lambda: self.runner.extend(reqs))
        steps = []
        for _ in range(DECODE_STEPS):
            dt, (next_ids, _) = self._timed(lambda: self.runner.decode(next_ids, batch))
            steps.append(dt)
        kept = steps[DECODE_WARMUP:]
        return dict(latency_s=statistics.median(kept), latency_min_s=min(kept), latency_max_s=max(kept))

    def prefill(self, prefix, n_new):
        times = []
        for _ in range(PREFILL_REPEATS):
            self.runner.clear()
            req = self._req(self._alloc(prefix), n_new, 1)
            dt, _ = self._timed(lambda: self.runner.extend([req]))
            times.append(dt)
        return dict(latency_s=statistics.median(times), latency_min_s=min(times), latency_max_s=max(times))

    def extend_mixed(self, prefix, n_new, batch, context):
        times = []
        for _ in range(PREFILL_REPEATS):
            self.runner.clear()
            prefixes = self._prefixes([context] * batch)
            reqs = [self._req(self._alloc(prefix), n_new, 1)] + [self._req(p, 1, 1) for p in prefixes]
            dt, _ = self._timed(lambda: self.runner.extend(reqs))
            times.append(dt)
        return dict(latency_s=statistics.median(times), latency_min_s=min(times), latency_max_s=max(times))


def grid(kind, capacity, max_context):
    """Measurement points whose total KV (every request distinct) fits in the pool."""
    budget = int(0.95 * capacity) - 64 * (DECODE_STEPS + 4)
    fits = lambda total, largest: total <= budget and largest <= max_context
    batches = BATCHES if kind == 'full' else [1, 4, 16]
    ctxs = [c for c in CONTEXTS if fits(c, c)]
    pts = [('decode', dict(contexts=[c] * b)) for c in ctxs for b in batches if fits(b * c, c)]
    pts += [('prefill', dict(prefix=p, n_new=n)) for p in PREFIXES for n in CHUNKS if fits(p + n, p + n)]
    top = max(ctxs)
    for cs in ([top // 2] + [top // 32] * 7, [top // 4] * 2 + [top // 64] * 14, [top // 4] + [K] * 15,
               [top // 8, top // 16, top // 32, top // 64], [16 * K, 4 * K, 4 * K, K, K, K, K, K]):
        if fits(sum(cs), max(cs)):
            pts.append(('mixed', dict(contexts=sorted(cs, reverse=True))))
    for b in (1, 4, 16):
        for c in (16 * K, 128 * K):
            if fits(8192 + b * c, c):
                pts.append(('extend', dict(prefix=0, n_new=8192, batch=b, context=c)))
    return pts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ServerArgs.add_cli_args(parser)
    parser.add_argument('--out', required=True)
    parser.add_argument('--grid', choices=['dev', 'full'], default='dev')
    parser.add_argument('--max-context', type=int, default=1_000_000)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    server_args = ServerArgs.from_cli_args(args)
    server_args.load_format = 'dummy'
    server_args.cuda_graph_max_bs = max(BATCHES)
    server_args.disable_radix_cache = True
    _set_envs_and_config(server_args)

    prof = Profiler(server_args)
    import sglang, flashinfer
    meta = dict(tag=args.tag, gpu=torch.cuda.get_device_name(0), host=platform.node(),
                torch=torch.__version__, cuda=torch.version.cuda, sglang=sglang.__version__,
                flashinfer=flashinfer.__version__, model=server_args.model_path, dtype=server_args.dtype,
                kv_cache_dtype=server_args.kv_cache_dtype, attention_backend=prof.mr.server_args.attention_backend,
                page_size=server_args.page_size, kv_capacity_tokens=prof.capacity,
                cuda_graph=not server_args.disable_cuda_graph)
    print(json.dumps(meta), flush=True)
    # Warm up kernels and CUDA graphs once before measuring.
    prof.prefill(0, 512)
    prof.decode([K] * 4)
    points = grid(args.grid, prof.capacity, args.max_context)
    print(f'{len(points)} points, KV capacity {prof.capacity:,} tokens', flush=True)
    with open(args.out, 'a') as out:
        for i, (kind, params) in enumerate(points, 1):
            t0 = time.time()
            try:
                if kind == 'decode' or kind == 'mixed':
                    res = prof.decode(params['contexts'])
                elif kind == 'prefill':
                    res = prof.prefill(params['prefix'], params['n_new'])
                else:
                    res = prof.extend_mixed(params['prefix'], params['n_new'], params['batch'], params['context'])
                err = None
            except Exception as exc:  # record and continue (e.g. out of memory at the largest points)
                res, err = {}, f'{type(exc).__name__}: {exc}'
                traceback.print_exc()
                torch.cuda.empty_cache()
            row = dict(kind=kind, **params, **res, error=err, wall_s=time.time() - t0, **meta)
            if 'contexts' in row:  # keep lines short: summarize the context list
                cs = row.pop('contexts')
                row.update(batch=len(cs), context_sum=sum(cs), context_max=max(cs), contexts=cs if kind == 'mixed' else None)
            out.write(json.dumps(row) + '\n')
            out.flush()
            lat = res.get('latency_s')
            print(f'[{i}/{len(points)}] {kind} {params if kind != "decode" else (len(params["contexts"]), params["contexts"][0])}'
                  f' -> {lat * 1e3:.2f} ms' if lat else f'[{i}/{len(points)}] {kind} {params} -> {err}', flush=True)


if __name__ == '__main__':
    main()
