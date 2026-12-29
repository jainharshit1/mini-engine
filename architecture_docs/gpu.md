# Running on a GPU: device support and attention backends

Code: `engine/config.py` (`torch_device`, `torch_dtype`), `engine/attention_backends.py`, `engine/decode_graph.py`, `engine/prefill_graph.py`,
`engine/merged_layer.py`,
`StepInput.to(device)` in `engine/input_batch.py`.
Tests: `tests/test_attention_backends.py`, `tests/test_decode_graph.py`, `tests/test_prefill_graph.py`, `tests/test_merged_layer.py`,
`tests/test_prepare_ahead.py`.

The same code runs on a laptop CPU and on any NVIDIA GPU. Only settings change.

## Status

Runs on an RTX A5000 with PyTorch 2.11.0+cu128 and FlashInfer 0.6.10. Decode speed in tokens/s, all requests together
(ShareGPT prompts, BF16, 256 new tokens, `scripts/bench_engine.py`, Dec 26-27, 2026; in brackets: share of vLLM):

| Requests | Job by job | Recorded | + merged jobs | + next step prepared ahead | vLLM 0.26.0 |
|---|---|---|---|---|---|
| 1 | 56 (15%) | 183 (50%) | 277 (76%) | 341 (93%) | 366 |
| 8 | 423 (19%) | 1,266 (56%) | 1,871 (82%) | 2,292 (100%) | 2,281 |
| 32 | 1,713 (30%) | 3,917 (68%) | 5,329 (92%) | 6,110 (105%) | 5,797 |
| 64 | 3,257 (41%) | 5,938 (75%) | 7,581 (95%) | 8,402 (105%) | 7,968 |

The last two columns are averages of 3 runs, the others are single runs.

Prefill in ms: 13.6 / 23.0 / 126 / 270; vLLM: 9.5 / 29.2 / 134 / 273.

Through the HTTP server, engine still in a thread of the server (vLLM's benchmark tool, ShareGPT, 1,000 requests, 100
for 1 user, average of 2 runs, Dec 28):

| Users | Tokens/s, ours | vLLM | Share | Median ms per token, ours / vLLM | Median ms to first token, ours / vLLM |
|---|---|---|---|---|---|
| 1 | 316 | 341 | 93% | 3.11 / 2.81 | 18.4 / 23.8 |
| 8 | 1,900 | 1,956 | 97% | 4.04 / 3.90 | 22.9 / 25.3 |
| 32 | 4,553 | 4,668 | 98% | 6.68 / 6.42 | 28.6 / 39.7 |
| 64 | 5,958 | 5,982 | 100% | 10.07 / 9.75 | 36.9 / 51.6 |

The same with the engine in a process of its own ([server.md](server.md), `MINI_ENGINE_ENGINE_PROCESS=on`), Dec 28:

| Users | Tokens/s, one process | Two processes | vLLM | Share | Median ms per token, ours / vLLM | Median ms to first token, ours / vLLM |
|---|---|---|---|---|---|---|
| 32 | 4,589 | 4,709 | 4,753 | 99% | 6.48 / 6.29 | 26.9 / 39.0 |
| 64 | 5,950 | 6,241 | 6,014 | 104% | 9.62 / 9.69 | 33.9 / 51.2 |

vLLM with our attention kernel (FlashInfer instead of its choice, FlashAttention), engine alone, 1 run, Dec 28:

| Requests | vLLM, FlashAttention | vLLM, FlashInfer | Ours, FlashInfer |
|---|---|---|---|
| 1 | 366 | 333 | 342 |
| 8 | 2,281 | 2,180 | 2,301 |
| 32 | 5,797 | 5,848 | 6,092 |
| 64 | 7,968 | 8,233 | 8,353 |

So the kernel explains about two thirds of our lead with 64 requests, and why we are behind with 1. Its prefill of 1
request took 6.3 ms, ours 13.4 ms.

With recorded prefill steps (below), through the server with two processes, 2 runs each, Dec 28:

| Users | Tokens/s, not recorded | Recorded | vLLM | Share | Median ms per token, ours / vLLM | Median ms to first token, ours / vLLM |
|---|---|---|---|---|---|---|
| 32 | 4,651 | 4,893 (+5.2%) | 4,752 | 103% | 6.21 / 6.32 | 24.8 / 38.0 |
| 64 | 6,061 | 6,172 (+1.8%) | 6,003 | 103% | 9.69 / 9.73 | 34.7 / 50.5 |

Engine alone, prefill of 1 request (24 tokens): 13.4 -> 5.2 ms; vLLM 6.3 ms with the same kernel, 9.5 with its own.

What is left: steps with a prefill are not prepared ahead, and with 64 users recording them gained less than expected.
Before they were recorded: 12% of the steps but 30% of the time
with 32 users, 18% and 35% with 64.

## Settings

| Key | Values | `auto` means |
|---|---|---|
| `MINI_ENGINE_DEVICE` | `auto`, `cpu`, `cuda` | the GPU if torch can use one, else the CPU |
| `MINI_ENGINE_DTYPE` | `auto`, `float32`, `bfloat16`, `float16` | CPU: `float32`. GPU: `bfloat16` if the hardware has it, else `float16` |
| `MINI_ENGINE_ATTENTION_BACKEND` | `auto`, `torch`, `flashinfer` | `flashinfer` on a GPU if installed, else `torch` (with a warning on a GPU) |
| `MINI_ENGINE_DECODE_GRAPH` | `auto`, `on`, `off` | on with the `flashinfer` attention, else off |
| `MINI_ENGINE_PREFILL_GRAPH` | `auto`, `on`, `off` | on when decode steps are recorded, else off |
| `MINI_ENGINE_MERGE_GPU_JOBS` | `auto`, `on`, `off` | on on a GPU, else off |
| `MINI_ENGINE_PREPARE_AHEAD` | `auto`, `on`, `off` | on when decode steps are recorded, else off |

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
| 4 | GPU | `forward_batch`, or the replay of a recorded decode step | logits $[R, 151936]$ |
| 5 | GPU | `sample`: scores to 32-bit (since Dec 28, after the measurements above), then pick | next IDs $[R]$ |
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

## Recorded decode steps (`engine/decode_graph.py`)

**Why.** One decode step is about 1,500 small GPU jobs. Python launched them one by one, and that set the pace:

| Requests | Step | Launching | Waiting for the GPU | Everything else |
|---|---|---|---|---|
| 1 | 18.19 ms | 17.28 | 0.44 | 0.47 |
| 64 | 18.66 ms | 17.49 | 0.48 | 0.69 |

**What.** A CUDA graph keeps the finished list of jobs. At startup the decode step is recorded once per size; after
that a step is: copy the inputs in, plan the attention (CPU), one replay. The GPU's own work stays the same; only the
gaps between jobs go away.

A recorded job names fixed addresses and a fixed number of rows. Two consequences:

**1. Fixed input tensors** (`DecodeInputBuffers`), one set per recorded size $S$. $R$ rows are real, $S - R$ are dummies:

| Tensor | Shape | Dummy rows |
|---|---|---|
| `step_inp_tok_ids` | $[S]$ | 0 |
| `position_of_token` | $[S]$ | 0 |
| `cache_slot_of_token` | $[S]$ | first row of the padding block |
| `first_block_index_of_req` | $[S+1]$ | 1 block each |
| `block_ids` | $[P + S - R]$, room for $S \cdot$ `max_blocks_per_req` | the padding block |
| `len_last_block_of_req` | $[S]$ | 1 |

The **padding block** is one extra block of the pool (`BlockPool.padding_block_id`) that is never given to a request.
Dummy rows still write K and V somewhere; without it they would overwrite a user's cache.

**2. A few sizes**, 1, 2, 4, then every multiple of 8 up to `MINI_ENGINE_MAX_NUM_SEQS`. $R$ requests use the smallest
$S \ge R$; the output is `logits` $[S, 151936]$ and the first $R$ rows are kept. With 5 requests: size 8, 3 dummies.

| Step | How it runs |
|---|---|
| every request has exactly 1 new token | replay |
| somebody prefills (alone or mixed with decodes) | next section |

FlashInfer's `plan()` cannot be recorded, so it runs before every replay and refills the kernel's fixed tensors. In
its recording mode the launch size depends only on $S$; `FlashInferRecordedDecode` checks that at every step.

Recordings live in memory only and are made again at every start. The space for results passed between jobs is
shared by all sizes, because only one recording runs at a time.

## Recorded prefill steps (`engine/prefill_graph.py`)

**Why.** In real traffic a new request joins while others decode. Such a step took 15.6 ms, a recorded decode step
7.35 ms (64 users), because Python still launched its jobs one by one.

**What.** The same trick, but here the number of new tokens $N$ changes every time. A few sizes $T$ from 128 to 1024
are recorded (`TOKEN_SIZES_TO_RECORD`), and $T - N$ dummy tokens fill a step up. The number of requests is fixed as well:
$G$ = `max_num_seqs` + 1 rows.

Example: 60 decoding requests and one 100-token prompt, `max_num_seqs` = 64. $N = 160$, $T = 256$, $G = 65$:

| Rows | Who | Tokens each |
|---|---|---|
| 0 .. 59 | decoding requests | 1 |
| 60 | the new prompt | 100 |
| 61 .. 63 | empty | 0 |
| 64 | the padding request | 96 dummies |

| Tensor (`PrefillInputBuffers`) | Shape | Padding |
|---|---|---|
| `step_inp_tok_ids`, `position_of_token`, `cache_slot_of_token` | $[T]$ each | token 0, position 0, the padding block |
| `last_token_index_of_req` | $[G]$ | empty rows: 0, result dropped |
| `first_query_index_of_req` | $[G+1]$, always ends at $T$ | the last row owns the dummies |
| `first_block_index_of_req`, `len_last_block_of_req` | $[G+1]$, $[G]$ | the padding request has as many positions as dummies |
| `block_ids` | all block tables | the padding block, as often as needed |

Layers 1 to 27 use FlashInfer's prefill kernel with queries $[T, 16, 128]$, the last layer the decode kernel with
$[G, 16, 128]$: queries are still skipped for tokens nobody needs. Output: logits $[G, 151936]$, the first $R$ rows are kept.

| Step | How it runs |
|---|---|
| only decoding | decode recording |
| with a prefill, $N \le 1024$ | prefill recording |
| with a prefill, $N > 1024$ | `forward_batch`, job by job: there the GPU's own work takes most of the time |

Costs: a longer startup, some GPU memory, and work for dummies. In recording mode the prefill kernel also handles queries in
larger groups, which wastes some of its work on decoding requests. If that shows, their rows could get the decode kernel.
$T \ge G$ is needed, so sizes smaller than that are not recorded. The recordings share the space of the decode recordings.

**Where the time goes** (engine alone, ShareGPT, sizes 128, 256, 512 and 1024, Dec 28). Launching fell from 14.3 to 1.6 ms, but
the GPU needs $8.4 + 0.013 \, T$ ms per step with 64 users ($6.0 + 0.013 \, T$ with 32), whatever the number of real tokens:

| Tokens in the step | ms, job by job (32 / 64 users) | ms, recorded | of that dummies |
|---|---|---|---|
| up to 128 | 15.1 / 15.5 | 9.0 / 11.6 | 0.7 / 0.4 |
| up to 256 | 15.3 / 15.7 | 10.6 / 13.3 | 0.8 / 1.0 |
| up to 512 | 15.2 / 15.6 | 14.1 / 16.9 | 1.8 / 1.7 |
| up to 1024 | 16.8 / 19.5 | 20.5 / 23.6 | 4.1 / 4.0 |

So large steps got slower. Share of all time that is lost with 32 / 64 users: dummies 3.2 / 3.2%, the GPU waiting between steps
2.7 / 3.0%, the kernel's larger groups 2.5 / 3.5% (estimated from the decode step). Against the first, 11 sizes are recorded since
then; not measured yet. Recording 2048 would not help: 35 ms, against 29 job by job.

## Merged GPU jobs (`engine/merged_layer.py`)

**Why.** After recording, a step was 5.35 ms with 1 request: 0.64 ms of Python and 4.71 ms of GPU replay (64 requests:
0.88 and 9.20 ms). The GPU still ran about 1,500 small jobs, about 53 per layer:

| Part of a layer | Jobs as ordinary PyTorch |
|---|---|
| 4 RMSNorms, 8 each | 32 |
| RoPE on Q and K | 10 |
| matrix multiplies | 4 |
| K and V into the cache | 2 |
| SiLU, multiply, two additions | 4 |
| attention kernel | 1 |

Every job has a start-up cost, and writes its whole result to memory for the next one to read back.

**What.** `torch.compile` turns a function into a few kernels that each do several of these steps. We compile the two
stretches of a layer that are only math:

| Piece | Input | Output |
|---|---|---|
| `before_attention`: RMSNorm, QKV multiply, QK-norm, RoPE | $x\ [N, 1024]$ | $q\ [N, 16, 128]$, $k, v\ [N, 8, 128]$ |
| *not compiled:* write $k, v$ into the cache; attention kernel | $q$ | $[N, 16, 128]$ |
| `after_attention`: output multiply, add, RMSNorm, MLP, add | $x$, attention output | $x\ [N, 1024]$ |

Two more compiled functions complete the step ($R$ = requests):

| Piece | Input | Output |
|---|---|---|
| `before_attention_last_layer`: only in steps with a prefill | $x\ [N, 1024]$ | $q\ [R, 16, 128]$, $k, v\ [N, 8, 128]$ |
| `final_scores`: RMSNorm, output matrix | $x\ [R, 1024]$ | logits $[R, 151936]$ |

In the last layer only each request's last token goes on, so its queries and MLP run for $R$ tokens instead of $N$,
while K and V are still made for all $N$. In a decode step every token is a last token, and the normal version is used.

The weights are arguments, so all layers share the same compiled code. The compiler makes one version for the first
size it sees, one for all other sizes, and special ones where a size is 1. `MergedLayer.compile_ahead` triggers all of
them at startup, so no user ever waits for the compiler.

The first start on a machine compiles for a while; the result is kept in the temporary folder (`TMPDIR`) for later starts.

## Preparing a step ahead (`LLMEngine.step`)

**Why.** With merged jobs a step was 3.51 ms with 1 request, of which 0.68 ms were Python (64 requests: 7.74 and
0.95 ms). The GPU waited during that time.

```
waiting:  [Python][ GPU step 1 ][Python][ GPU step 2 ]
ahead:    [Python][ GPU step 1 ][ GPU step 2 ][ GPU step 3 ]
                  [Python: 2   ][Python: 3   ]
```

**What.** `step()` has two halves. `_launch_step()` plans a step and starts it without waiting; `_collect_step()` waits for
its tokens, stores them and finds who is finished. With `MINI_ENGINE_PREPARE_AHEAD` the next step is launched before
this one is collected. Its input tokens are not known to Python yet, so they are copied inside the GPU:

$$\text{step\_inp\_tok\_ids}[r] = \text{next\_ids\_on\_gpu}[\text{row\_in\_previous\_step}[r]]$$

`next_ids_on_gpu` is $[R_{previous}]$, `row_in_previous_step` is $[R]$: rows move when a request leaves.
In the table, a token that was not read yet is `UNKNOWN_TOKEN_ID`.

**When.** Only if the next step is certain to be plain decoding: everybody has 1 token to run, no waiting request has a
free row, and there are enough free blocks that nobody is preempted. Otherwise the engine waits as before.

| Case | What happens |
|---|---|
| `max_tokens` reached | known in advance: the request gives back its row and blocks before the next step is planned |
| end or stop token | known one step late: the request's token in the step already launched is thrown away |
| abort | the same |
| freed blocks | may be reused at once: the GPU runs steps in order, so the new owner writes later |
| prefix caching | a block is registered when all its tokens are known |

**Copies.** An ordinary CPU-to-GPU copy makes the CPU wait for all earlier GPU work, which would undo the gain. So inputs go
through pinned memory with `non_blocking` copies, FlashInfer's `plan()` gets the block IDs already on the GPU, and an
event tells when the pinned memory may be refilled. `test_launching_does_not_wait_for_the_gpu` checks this.

## Install and run (Linux, Python 3.11+)

**Which versions?** `nvidia-smi` shows the newest CUDA version the driver supports. PyTorch's and FlashInfer's newest
versions need CUDA 13. With a CUDA 12 driver (tested: 550, "CUDA Version: 12.4") use this instead of the block below:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install flashinfer-python==0.6.10
pip install flashinfer-jit-cache==0.6.10 --index-url https://flashinfer.ai/whl/cu128   # ready-made kernels
pip install -e ".[dev]"                                                                # not [gpu]: it is not pinned
```

With a CUDA 13 driver:


```bash
pip install -e ".[dev,gpu]"
flashinfer download-kernels --mode minimal     # ready-made kernels for this GPU; without it they are compiled on first use
```

Then, for both:

```bash
hf download Qwen/Qwen3-0.6B --local-dir Qwen3-0.6B
python -m pytest -q tests/test_attention_backends.py tests/test_decode_graph.py tests/test_prefill_graph.py tests/test_merged_layer.py tests/test_prepare_ahead.py    # nothing should be skipped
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
- steps with a prefill are recorded but not prepared ahead
