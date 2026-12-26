# Running on a GPU: device support and attention backends

Code: `engine/config.py` (`torch_device`, `torch_dtype`), `engine/attention_backends.py`,
`StepInput.to(device)` in `engine/input_batch.py`.
Tests: `tests/test_attention_backends.py`.

The same code runs on a laptop CPU and on any NVIDIA GPU. Only settings change.

## Status

Checked without a GPU: the FlashInfer plan against a slow Python stand-in that follows FlashInfer 0.7.8's
documented rules, and device placement with PyTorch's fake CUDA tensors. **Not run on a real GPU yet**:
run the tests below on one first (three FlashInfer tests and one GPU test are skipped without it).

## Settings

| Key | Values | `auto` means |
|---|---|---|
| `MINI_ENGINE_DEVICE` | `auto`, `cpu`, `cuda` | the GPU if torch can use one, else the CPU |
| `MINI_ENGINE_DTYPE` | `auto`, `float32`, `bfloat16`, `float16` | CPU: `float32`. GPU: `bfloat16` if the hardware has it, else `float16` |
| `MINI_ENGINE_ATTENTION_BACKEND` | `auto`, `torch`, `flashinfer` | `flashinfer` on a GPU if installed, else `torch` (with a warning on a GPU) |

| Machine | device | dtype | attention |
|---|---|---|---|
| laptop | cpu | float32 | torch |
| Kaggle T4 | cuda | float16 | flashinfer |
| RTX A5000 | cuda | bfloat16 | flashinfer |

## What lives where

| On the CPU (decisions) | On the GPU (math) |
|---|---|
| scheduler, requests, block tables, hashes, ref counts | weights, RoPE table |
| the `InputBatch` table | KV cache `k`, `v` |
| the finish check | the whole forward pass, the sampler |

One step ($R$ requests, $N$ new tokens, $P$ blocks in use by them):

| # | Where | What | Shape |
|---|---|---|---|
| 1 | CPU | `schedule()`, `prepare()` | |
| 2 | CPU -> GPU | token IDs, positions, cache slots, last-token indices | $[N], [N], [N], [R]$ |
| 3 | CPU -> GPU | `plan_step()`: block tables | $[P]$ |
| 4 | GPU | `forward_batch` | logits $[R, 151936]$ |
| 5 | GPU | `sample` | next IDs $[R]$ |
| 6 | GPU -> CPU | next IDs (the CPU waits here for the GPU) | $[R]$ |
| 7 | CPU | `append_tokens`, finish check | |

Only $R$ numbers come back, never the logits.

## Attention backends

`attention_step` does Q/K/V, QK-norm, RoPE and the cache write itself, then calls the backend:

| Method | When | Job |
|---|---|---|
| `plan_step(step)` | once per step | prepare what every layer shares (block tables are the same in all layers) |
| `run(q, layer, cache, is_last_layer)` | once per layer | $[Q, H, D] \to [Q, H, D]$; $Q = N$, or $Q = R$ in the last layer |

| | `torch` | `flashinfer` |
|---|---|---|
| requests | one after another | all in one kernel launch |
| K/V | copied out of the pool, every layer | read in place through the block tables |
| runs on | everything | NVIDIA GPU, `bfloat16` / `float16` |
| use | reference, CPU | the real GPU path |

### What FlashInfer is told

Block size 4; request A has 6 positions in blocks $[7, 2]$, request B has 3 positions in block $[5]$:

| Name in our code | FlashInfer's name | Value | Meaning |
|---|---|---|---|
| `block_ids` | `paged_kv_indices` | $[7, 2, 5]$ | all block tables, one after another |
| `first_block_index_of_req` | `paged_kv_indptr` | $[0, 2, 3]$ | request $r$ owns `block_ids[first[r] : first[r+1]]` |
| `len_last_block_of_req` | `paged_kv_last_page_len` | $[2, 3]$ | positions used in the last block |
| `first_query_index_of_req` | `qo_indptr` | e.g. $[0, 6, 7]$ | A runs 6 tokens (prefill), B runs 1 (decode) |

The K/V layout FlashInfer wants, $[\text{blocks}, \text{block size}, KV, D]$, is our pool seen through a
`view` (`BlockPool.paged_k_v`): same memory, no copy.

### Two kernels

| Kernel | Queries per request | Used for |
|---|---|---|
| prefill (`causal=True`) | any number | a step where someone prefills, all layers but the last |
| decode | exactly 1 | a step where everybody decodes; the last layer always |

The causal mask is lined up at the end: with `end` positions and $n$ queries, query $i$ sees positions
$0 \ldots \text{end} - n + i$. That is exactly our prompt chunk after $c$ cached tokens, so chunked prefill
and prefix-cache hits need nothing special.

## Install and run (Linux, Python 3.11+)

```bash
pip install -e ".[dev,gpu]"
flashinfer download-kernels --mode minimal     # ready-made kernels for this GPU; without it they are compiled on first use
hf download Qwen/Qwen3-0.6B --local-dir Qwen3-0.6B
python -m pytest -q tests/test_attention_backends.py    # nothing should be skipped
python scripts/generate.py
python scripts/bench_batch.py --save
```

To measure what FlashInfer gives, run the benchmark a second time with the other backend:

```bash
MINI_ENGINE_ATTENTION_BACKEND=torch python scripts/bench_batch.py --save
```

## Good to know

| Point | Why |
|---|---|
| seeded sampling can differ between CPU and GPU | their random generators are different; each is repeatable on its own |
| greedy text can differ from FP32 now and then | FP16/BF16 rounding can flip a near tie |
| FP16 has a small range (about $\pm 65{,}504$) | the model was published in BF16; on a T4 check that answers look normal. Garbage or endless `!` means an overflow |
| the first run is slow | kernels are downloaded or compiled once; `generate.py` and `bench_batch.py` warm up before timing |
| tune `MINI_ENGINE_MAX_NUM_BATCHED_TOKENS` | 256 was chosen for the laptop; see NOTES #3 |
| `NUM_BLOCKS=auto` does not look at GPU memory | it is still `max_num_seqs` full requests |

## Not done yet

- our own paged attention kernel in Triton, as a third backend
- CUDA graphs
- fused RMSNorm / MLP kernels
