# Prefix caching (hash chain)

Code: `engine/kv_cache.py` (`hash_block`, `BlockPool`), `engine/request.py` (`block_hashes`,
`update_block_hashes`), `engine/scheduler.py` (admission with hits, `cache_full_blocks`, preemption),
`engine/llm_engine.py` (registers full blocks after each step). Setting: `MINI_ENGINE_ENABLE_PREFIX_CACHING`
in `config.env` (default `true`). Tests: `tests/test_prefix_cache.py`.

## Idea

Requests that start with the same tokens (a system prompt, earlier turns of a chat) reuse the K/V
already in the cache instead of computing it again. A token's K/V depends on every token before it, so
only a prefix starting at position 0 can be reused, and only **full** blocks are shared:

```
positions:  0 ............ 15 | 16 ........... 31 | 32 ... 39
A:          [ block 7, full   ] [ block 2, full   ] [ block 9: system end + A's text ]
B:          [ block 7 (shared)] [ block 2 (shared)] [ block 4: system end + B's text ]
```

$$\text{block table of A} = \begin{bmatrix} 7 & 2 & 9 \end{bmatrix} \qquad \text{block table of B} = \begin{bmatrix} 7 & 2 & 4 \end{bmatrix} \qquad \texttt{ref\_count}[7] = \texttt{ref\_count}[2] = 2$$

B starts with $c = 32$ and prefills only positions 32 onward. New tokens are always written into a block
nobody else uses (shared blocks are full), so no copy-on-write is needed.

## Naming a block: the hash chain

$$h_0 = \text{hash}(\text{None},\ t_0 \dots t_{15}), \qquad h_i = \text{hash}(h_{i-1},\ t_{16i} \dots t_{16i+15})$$

Same name only if everything from position 0 to the block's end is the same. `block_id_of_hash` finds
the block. (A radix tree stores the same information as an explicit tree; see NOTES.md #1.)

## Cache salt (separating users or tenants)

Sharing between users leaks timing: a request whose prompt matches another user's cached prompt is
faster, so an attacker can guess other users' prompts piece by piece. A **salt** is mixed into block 0:

$$h_0 = \text{hash}(\textbf{salt},\ t_0 \dots t_{15}) \quad \text{instead of} \quad \text{hash}(\text{None},\ t_0 \dots t_{15})$$

Every later hash is built on $h_0$, so salting block 0 changes the whole chain. Requests share blocks only
if their salts match.

| Where | What |
|---|---|
| `LLMEngine.add_request(..., cache_salt=None)` | the caller passes it; `None` = the shared default |
| `Request.cache_salt` | stored with the request |
| `Request.update_block_hashes` | block 0's parent hash is the salt |

The salt is **only** an input to the hash: it is not a token and changes neither the K/V nor the answer.
It should be set by the layer that knows who sent the request (later: the server, from the API key), not
chosen freely by clients; otherwise an attacker could send the victim's salt.

## States of a block

| `ref_count_of_block[b]` | `hash_of_block[b]` | State | In a free list? |
|---|---|---|---|
| ≥ 1 | hash | in use, full and cached (maybe shared) | no |
| ≥ 1 | `None` | in use, being filled | no |
| 0 | hash | free but cached: reusable until evicted | `cached_free_block_ids` |
| 0 | `None` | free and empty | `empty_free_block_ids` |

**Handing out a block (`_take_free_block`, option B):** an empty one first; only when none is left,
the least recently freed cached one, whose hash is then removed (eviction). Plain LRU (vLLM) would
sometimes evict useful K/V while an empty block waits, e.g. the partly filled last block of a request
that just finished.

**Freeing (`free_blocks`):** reference count −1 for each block, last block first; blocks reaching 0 go
to the empty list (no hash) or to the end of the cached list (hash kept).

## Flow

| When | What | Code |
|---|---|---|
| admission (phase 2) | hash the full blocks of prompt + outputs; find the longest cached run, at most $L-1$ tokens; start at $c$ = hit tokens; first chunk from there | `update_block_hashes`, `find_cached_prefix`, `allocate_blocks(..., cached_block_ids)`, `batch.add(..., num_tokens_cached)` |
| after every step | rows whose cached count crossed a block boundary register their newly full blocks (before anyone finishes, so finished requests leave cached blocks) | `LLMEngine.step` -> `Scheduler.cache_full_blocks` -> `BlockPool.cache_full_blocks` |
| finish / abort / preemption | reference counts −1; cached blocks stay findable | `free_blocks` |
| preemption decision | a victim gives back only blocks with reference count 1 | `num_blocks_returned_if_freed`, `_num_requests_that_fit` |

**Why at most $L - 1$ tokens are reused:** the last token's logits give the first new token, so at least
one token is computed. A prompt of exactly 2 blocks reuses block 0 and recomputes block 1 into a new
block.

**Admission counts unused hits:** a hit block with reference count 0 leaves the free list when taken,
so it counts against free blocks like a new block.

**Preemption is conservative:** a block shared by two victims is counted by neither, so the formula can
preempt one request more than needed, never fewer.

## Measured (tiny model, block 16, 40-token shared prompt, 4 users one after another)

| Prefix caching | Tokens per prefill step (users 1..4) | Hit rate |
|---|---|---|
| off | 42, 43, 41, 42 | 0% |
| on | 42, 11, 9, 10 | 57% |

Users 2–4 reuse 32 of the 40 shared tokens (2 full blocks); positions 32–39 sit in a partly filled block
and are recomputed. Answers are identical (tests compare against runs with prefix caching off).

## Not done yet

| Next | Idea |
|---|---|
| cache-aware scheduling | admit waiting requests with the longest cached prefix first (watch for starvation) |
| CPU-memory tier (GPU) | keep evicted blocks in CPU RAM; load them back instead of recomputing |
| radix tree | comparison implementation (NOTES.md #1) |
