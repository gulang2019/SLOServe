# Step-time profiling for the simulator's performance model

`profile_steps.py` measures per-step GPU time of a model with SGLang's `ModelRunner`
(dummy weights); `fit_perf.py` fits the `PerfModel` form to the measurements. The
fitted profile lives in `benchmark/perf_model.json`.

## Current profile: `Qwen/Qwen2.5-7B-Instruct@A100-80GB`

| Setting | Value |
|---|---|
| GPU | A100 80GB PCIe (federer.s3d.cmu.edu, GPU 0) |
| Software | SGLang 0.5.10.post1, FlashInfer 0.6.7.post3, torch 2.9.1+cu128 (runs on driver 550 / CUDA 12.4) |
| Model | Qwen2.5-7B-Instruct config (dense attention), context limit raised to 1,010,000; bf16 weights and KV; CUDA graphs; page size 1 |
| Grid | decode B in {1..64} x C in {1k..1M} with B*C within the 1.08M-token KV pool; prefill n in {512, 2k, 8k} on p in {0..512k} cached; mixed-context decode; prefill + decode in one forward |
| Fit | 62 points, mean abs error 1.3%, max 5.1% (held out: 1.4%) |

Coefficients (seconds): `a` 10.48 ms per pass, `b` 52.4 us per new token, `d` 0.0301 us per cached
token of a decode request (about 1.9 TB/s, the A100's bandwidth), `h` 0.970 us per cached token of a
prefill request, `e` 1.89 ns per new x cached token, `f` 1.63 ns per new^2, `g` 0.

## Findings and caveats

- **Prefill over a cached prefix needs its own coefficient (`h`).** With one shared `d`, small chunks
  on long prefixes were under-predicted by up to 35% and large ones over-predicted by 19%.
- **Mixed batches are modeled as two passes** (`split_mixed`): a prefill pass and a decode pass, each
  paying `a`. Running decodes inside SGLang's prefill forward was measured up to 23% slower than two
  passes when the decodes have long contexts (128k), so two passes is the cheaper way to run them and
  SGLang's default (it alternates prefill and decode batches).
- **Requests must not share a cached prefix in the profile.** On a 4090, 16 requests sharing one
  16k-token prefix read it from L2 and looked about 5x cheaper per context token. Every request gets its
  own KV, so only batch states that fit in the KV pool are measured (the only states a server can be in).
- **Qwen2.5-7B-Instruct-1M is not used**: its config enables Dual Chunk Attention with sparse prefill,
  which SGLang runs with a different backend; we profile standard dense attention instead.
- KV contents do not affect timing, so cached context is allocated (zeroed slots passed as a prefix-cache
  hit) rather than prefilled; only measured work is computed.

## Running

Local development (RTX 4090): `.venv-profile` (SGLang 0.5.10.post1). Federer: everything under
`/work5/jingwut/sloserve-profile` (venv, caches, harness, model config, results; `run_full.sh` sets PATH
to the venv and CUDA_HOME to CUDA 12.4 so FlashInfer can JIT-compile its kernels).

    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 python benchmark/profiling/profile_steps.py \
        --model-path <Qwen2.5-7B-Instruct dir> --dtype bfloat16 --context-length 1010000 \
        --max-running-requests 128 --mem-fraction-static 0.92 --grid full --out results/<name>.jsonl
    python benchmark/profiling/fit_perf.py results/<name>.jsonl --show
