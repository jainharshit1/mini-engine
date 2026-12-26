# Paged KV cache

Code: `engine/kv_cache.py` (`BlockPool`), `engine/input_batch.py` (`block_table` column, `prepare()`),
`engine/qwen3.py` (`attention_step` writes and reads through block tables),
`engine/scheduler.py` (blocks given as requests grow, preemption).
Tests: `tests/test_paged_cache.py`, `tests/test_preemption.py`.

## Why

Before: every request reserved one whole slot of `max_len_cache` positions the moment it started,
even if it only used a few of them. With paging, the cache is one shared pool of small **blocks**
(16 positions by default). A request only holds the blocks it needs, so many more requests fit
in the same memory.

```
one slot per request (before):            paged (now):
slot 0: [A A A A A . . . . . . . . .]      pool:  [A][B][A][C][B][ ][A][ ][ ] ...
slot 1: [B B B . . . . . . . . . . .]      A's block table: [0, 2, 6]
slot 2: [C C . . . . . . . . . . . .]      B's block table: [1, 4]
(reserved, mostly empty)                   C's block table: [3]
```

## The pool

| Name | Type, shape | Meaning |
|---|---|---|
| `k`, `v` | tensor `[num_layers, num_blocks * block_size, kv_heads, head_dim]` | the cached keys and values: one row per token position |
| `free_block_ids` | Python deque | blocks nobody owns |
| `block_table_of_req` | Python dict: request_id -> list of block IDs | which blocks hold each request's positions (the source of truth) |
| `max_len_cache` | int | most K/V positions one request may use |
| `max_blocks_per_req` | int | `ceil(max_len_cache / block_size)` |

One block, one layer = `2 x [block_size, kv_heads, head_dim]` numbers (K and V). For Qwen3-0.6B
in FP32 that is 128 KB per layer, about 3.5 MB over all 28 layers. The same block number is used
in every layer, so one block table serves all layers.

| Method | What it does |
|---|---|
| `allocate_blocks(request_id, num_positions)` | grow the request's table until it covers positions `0 .. num_positions-1`; returns the new block IDs, or `None` (nothing changed) if the pool does not have enough free blocks |
| `free_blocks(request_id)` | give all of the request's blocks back |
| `blocks_needed(num_positions)` | `ceil(num_positions / block_size)` |
| `BlockPool.for_requests(cfg, n, max_len_cache)` | a pool big enough for `n` requests that all reach `max_len_cache` |

## Where a token's K/V lives

Position `p` of a request is in block `block_table[p // block_size]`, at offset `p % block_size`:

```
cache_slot = block_table[p // block_size] * block_size + p % block_size
```

Example, block_size 16, block table `[0, 2, 6]`, position 37:
`37 // 16 = 2` -> third entry -> block 6; `37 % 16 = 5` -> `cache_slot = 6 * 16 + 5 = 101`.

## One step

| Where | What | Shape |
|---|---|---|
| `InputBatch.block_table` | each running request's block IDs (copied from the pool; -1 = none) | `[max_reqs, max_blocks_per_req]` |
| `prepare()` -> `cache_slot_of_token` | pool row of each new token (vLLM calls this `slot_mapping`) | `[N]` |
| `prepare()` -> `block_ids`, `num_blocks_of_req` | the blocks each request attends to, as one flat list | `[P]`, `[R]` |
| `StepInput.cache_slots_of_req` | (built only for the `torch` backend) pool rows of each request's positions `0 .. end-1` | `R` tensors of `[end]` |
| `attention_step` write | `cache.k[layer][cache_slot_of_token] = k` (one indexed write) | `[N, kv_heads, head_dim]` |
| attention read (`torch` backend) | `cache.k[layer][cache_slots]` gathers one request's history | `[end, kv_heads, head_dim]` |

On a GPU, the `flashinfer` backend reads through the block tables directly instead of gathering
a copy of each request's history (architecture_docs/gpu.md).

## Step (b): blocks given as requests grow, preemption when the pool runs out

Step (a) reserved blocks for `prompt + max_tokens - 1` positions at admission, so a request that stopped
early (EOS after 5 tokens) held blocks it never used. Step (b) gives a block only when a request writes
the first position of it. The cost: the pool can now run out while requests are running, so the
scheduler must sometimes **preempt** (pause) a request.

### How many blocks a request needs in this step

The scheduler never needs to know how long a request will run. Before every step it knows exactly how
many positions each request will write in that step:

| Symbol | Name in the code | Meaning |
|---|---|---|
| $c$ | `num_tokens_cached_of_req` | positions already written |
| $n$ | `num_new_tokens_of_req` | positions this step writes (1 when decoding) |
| $h$ | `num_blocks_held_of_req` (`InputBatch.num_blocks_of_req`) | blocks the request already holds |
| $u$ | `num_new_blocks_of_req` | blocks to give it now |

$$u = \max\left(0,\ \left\lceil \frac{c+n}{\text{block\_size}} \right\rceil - h\right)$$

While decoding ($n = 1$) this is 1 only when $c$ is a multiple of the block size (the current block is
full), so 15 of every 16 decode steps need no new block. The same formula covers chunked prefill later.

Example, block size 16, prompt 20:

| Step | Writes positions | $c+n$ | blocks needed | held before | new |
|---|---|---|---|---|---|
| 1 (admitted) | 0 .. 19 | 20 | 2 | 0 | 2 |
| 2 .. 13 | 20 .. 31 | 21 .. 32 | 2 | 2 | 0 |
| 14 | 32 | 33 | 3 | 2 | 1 |

### Two phases of `Scheduler.schedule()`

| Phase | Who | Blocks this step | If the pool is short |
|---|---|---|---|
| 1. grow (`_grow_running_requests`) | every running request, oldest first | $u$ (0 or 1 while decoding) | preempt the newest running requests |
| 2. admit (`_admit_waiting_requests`) | the front of `waiting` | $\lceil L / \text{block\_size} \rceil$ for its $L$ tokens to prefill | the request waits (never preempts anyone) |

Phase 2 is skipped in any step where phase 1 preempted someone: memory is tight, and admitting a new
request would only cause the next preemption.

### Preemption: who, and how many

Victims are always taken from the **newest** end of `running` (admission order). Older requests have done
more work, and the scheduler never has to undo a request it already planned for this step. So the
requests that run are always the oldest $m$. `_num_requests_that_fit` picks the largest $m$ with

$$\sum_{i=1}^{m} u_i \;\le\; F + \sum_{i=m+1}^{R} h_i$$

($F$ = free blocks; the victims give their $h$ blocks back). Both sums are cumulative sums, so this is a few
tensor operations instead of a loop. When the newest request is the one that needs a block, it is its
own victim. Example from `tests/test_preemption.py`: $u = [0,1,0,1,0]$, $h = [3,3,2,1,1]$, $F = 0$:

| $m$ (survivors) | victims | needed by survivors | $F$ + returned | fits? |
|---|---|---|---|---|
| 5 | none | 2 | 0 | no |
| 4 | E | 2 | 1 | no |
| 3 | D, E | 1 | 2 | **yes** |

### What `_preempt(request_id)` does

1. remove it from `running`
2. `cache.free_blocks(...)`: its blocks go back to the pool; its K/V is forgotten
3. `batch.remove(...)`: its table row is emptied (`schedule()` condenses afterwards)
4. status `WAITING`, `num_preemptions += 1`; **kept**: prompt, `output_token_ids`, params, `generator`
5. `waiting.appendleft(...)`: victims are taken newest first, so pushing each to the front leaves the
   oldest at the front

When it is admitted again, it prefills `prompt_and_output_token_ids` (prompt + everything it generated)
in one step. Recomputing gives exactly the same K/V, and the request keeps its own `torch.Generator`
(on the `Request`, not in the table), so greedy and seeded answers are identical to a run without
preemption. This is vLLM V1's "recompute" preemption; swapping K/V out to CPU memory is the other
classic option (see NOTES and the write-up for why recompute is preferred on GPUs).

### Admission reserve

How much: `MINI_ENGINE_ADMISSION_RESERVE_BLOCKS` in `config.env`; `auto` = `max_num_seqs` (8 by default,
so 8 blocks = 128 positions, about 1.6% of the default pool of 512 blocks).

While others are running, a new request is admitted only if

$$\lceil L / \text{block\_size} \rceil + \texttt{admission\_reserve\_blocks} \;\le\; \text{free blocks}$$

Default reserve = `max_num_seqs`: one block per running request, the most one decode step can need, so
the next step can always run without preempting. When **nothing** is running, the front request is
admitted without the reserve: there is nobody to protect. With chunked prefill, $L$ here is only the
first chunk, and a long request recomputed after a preemption also comes back chunk by chunk.

### Guarantees

| Guarantee | Why |
|---|---|
| a request running alone always finishes | startup check: the pool holds at least $\lceil \texttt{max\_len\_cache} / \text{block\_size} \rceil$ blocks |
| the preemption loop always ends | worst case every newer request is preempted; the oldest one fits alone |
| answers do not change | recompute rebuilds identical K/V; the generator lives on the `Request` |
| no starvation | preempted requests go to the front; FCFS `break` keeps the order |

## What changed in step (b), file by file

| File | Change |
|---|---|
| `engine/sampling_params.py` | `max_tokens: int \| None = None` (was `int = 16`); `None` = until EOS/stop or the engine limit |
| `engine/request.py` | `generator` and `num_preemptions` on the `Request`; `prompt_and_output_token_ids` property |
| `engine/kv_cache.py` | unchanged logic (`allocate_blocks` already grew a table); docstrings |
| `engine/input_batch.py` | `add(req_id, token_ids, block_ids, params, num_prompt_tokens=None, generator=None)`; new column `num_blocks_of_req`; new `append_block_ids(req_id, new_block_ids)` |
| `engine/scheduler.py` | `schedule()` returns the plan `num_tokens_to_run_of_req`; `_grow_running_requests`, `_num_requests_that_fit`, `_preempt`, `_admit_waiting_requests`; `admission_reserve_blocks`; `num_preemptions_total` |
| `engine/llm_engine.py` | startup checks (RoPE table length, pool holds one full request); `add_request` fills in `max_tokens` on a copy of the params; `admission_reserve_blocks`; `last_num_tokens_to_run_of_req` |
| `scripts/generate.py` | `--max-tokens` (default: none) and `--max-len-cache` (default 1024) |
| `tests/test_preemption.py` | new: survivors formula, identical answers under preemption, long request readmitted, reserve, `max_tokens=None`, startup checks |
| `tests/test_paged_cache.py` | blocks grow step by step; small shared pool still gives reference answers |
| `config.env`, `engine/config.py` | every engine-wide setting in one file (see architecture_docs/configuration.md) |

Step (c), chunked prefill, is done: see architecture_docs/chunked_prefill.md. Prefix caching is done: see
architecture_docs/prefix_caching.md (blocks get reference counts and hashes; the free list became two lists).

## Not done yet

| Next | Idea |
|---|---|
| CPU-memory tier (GPU only) | keep evicted blocks in CPU RAM instead of forgetting them; prefetch them back |
