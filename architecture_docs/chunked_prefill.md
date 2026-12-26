# Chunked prefill (step (c))

Code: `engine/scheduler.py` (`_split_token_budget`, `_admit_waiting_requests`), `engine/input_batch.py`
(`num_tokens_to_run_of_req` column, `prepare()`, `append_tokens()`), `engine/llm_engine.py` (`step()`).
Tests: `tests/test_chunked_prefill.py`, `tests/test_input_batch.py::test_prepare_runs_a_prompt_in_chunks`.

## Why

All requests in a step finish the step together, and step time grows with the number of tokens in it.
One 3,000-token prompt in a single step makes every decoding request wait for the whole prompt (on the
laptop, roughly a 12 s freeze between two words). Chunked prefill feeds a long prompt in pieces, so every
step stays within the token budget and decoding requests get a token every step.

It does **not** save KV-cache memory: the same K/V is stored in the end. It improves:

| What | How |
|---|---|
| time between tokens of the other requests | no step is bigger than `MINI_ENGINE_MAX_NUM_BATCHED_TOKENS` |
| GPU use | memory-bound decodes and a compute-bound prompt chunk share one read of the weights |
| temporary memory of a step | activations grow with tokens per step, now capped by the budget |
| two old limits | a prompt longer than the budget is accepted; a long preempted request comes back in chunks |

The cost: the long request's own first token comes a little later (it shares steps with others).

## One request's life with chunks (prompt 10, budget 4, alone)

| Step | Tokens fed | Positions | $c$ before | $c$ after | Token out? |
|---|---|---|---|---|---|
| 1 | $t_0 \dots t_3$ | 0–3 | 0 | 4 | no (more prompt to come) |
| 2 | $t_4 \dots t_7$ | 4–7 | 4 | 8 | no |
| 3 | $t_8, t_9$ | 8–9 | 8 | 10 | yes: $y_0$ |
| 4 | $y_0$ | 10 | 10 | 11 | yes: $y_1$ |

Between steps the request stays in `running` with its blocks; only $c$ (`num_tokens_cached_of_req`, a
column of `InputBatch`) says where it left off.

## Positions

Computed in `prepare()` every step (not stored):

$$\texttt{position\_of\_token} = c + \texttt{offset}, \qquad \texttt{offset} = 0, 1, \dots, n-1 \text{ inside this step's piece}$$

They drive RoPE (`cos_table[position]`), where the K/V is written
(`block_table[p // block_size] * block_size + p % block_size`) and the causal mask. Attention needs no
change: the attention already uses `q_pos = arange(end - n, end)` and reads keys `0 .. end-1`.
Mask of chunk 2 above (queries at positions 4–7, keys 0–7):

$$\begin{array}{c|cccccccc} & k_0 & k_1 & k_2 & k_3 & k_4 & k_5 & k_6 & k_7 \\ \hline q_4 & 1&1&1&1&1&0&0&0 \\ q_5 & 1&1&1&1&1&1&0&0 \\ q_6 & 1&1&1&1&1&1&1&0 \\ q_7 & 1&1&1&1&1&1&1&1 \end{array}$$

The answer is the same as a one-step prefill because the K/V at position $p$ depends only on tokens
$0 \dots p$, which are all in the cache when $p$'s chunk runs. (In floating point the last bits can differ,
because the matrix shapes differ: vLLM's "batch invariance" issue. The tests check tokens.)

## Splitting the budget: `Scheduler._split_token_budget`

Phase 1, running requests oldest first. $\ell_i$ = tokens request $i$ has not cached yet
(`num_tokens_left_of_req`; 1 for a decoding request), $B$ = `max_num_batched_tokens`, $R$ = running requests.

1. Every request runs at least 1 token, so decoding never stalls ($B \ge$ `max_num_seqs` $\ge R$ is checked at startup).
2. The spare budget $B - R$ goes to requests still in their prompt, oldest first:

$$\text{extra}_i = \min\Big(\ell_i - 1,\ \max\big(0,\ (B - R) - \sum_{j < i} (\ell_j - 1)\big)\Big), \qquad n_i = 1 + \text{extra}_i$$

One `cumsum`, no loop. Examples (`tests/test_chunked_prefill.py`):

| $\ell$ (oldest first) | $B$ | $n$ |
|---|---|---|
| [1, 1, 1] | 8 | [1, 1, 1] |
| [10, 1, 1] | 8 | [6, 1, 1] |
| [1, 10, 7] | 8 | [1, 6, 1] |

Phase 2 then admits waiting requests with what is left: a new request's first chunk is
$\min(L, \text{budget left})$, and it needs blocks only for that chunk.

## Which requests produce a token

`prepare()` marks `samples_token_of_req` = ($c + n$ = all known tokens), i.e. the step caches everything
the request knows. Only those rows:

| | samples (decode or last chunk) | mid-prompt chunk |
|---|---|---|
| sampled token | kept, appended, finish check | thrown away (vLLM does the same) |
| seeded generator | used | **not** passed to the sampler, so the random stream is not advanced and seeded answers match a run without chunks |
| `RequestOutput` | yes | none |

The logits of a mid-prompt row are still computed and thrown away (simple, as in vLLM); skipping them
in the last layer is a possible later optimization.

## Trace (tiny model, budget 8)

B and C decode; a 20-token prompt arrives before step 3:

| Step | Plan | Tokens out |
|---|---|---|
| 3 | B 1, C 1, LONG 6 | B, C |
| 4 | B 1, C 1, LONG 6 | B, C |
| 5 | B 1, C 1, LONG 6 | B, C |
| 6 | B 1, C 1, LONG 2 | B, C, LONG |

## What changed, file by file

| File | Change |
|---|---|
| `engine/input_batch.py` | column `num_tokens_to_run_of_req` (scheduler sets it; default = all uncached); `add(..., num_tokens_to_run=None)`; `prepare()` uses it and returns `samples_token_of_req`; `append_tokens(next_ids, samples_token_of_req)` does $c \mathrel{+}= n$ and stores only real tokens |
| `engine/scheduler.py` | `_split_token_budget`; phase 1 writes $n$ into the batch; phase 2 admits with a first chunk (the "prompt > budget left -> wait" rule and the "admit past the budget when idle" workaround are gone) |
| `engine/llm_engine.py` | `add_request` no longer rejects prompts longer than the budget; `step()` samples without the generator for mid-prompt rows, finishes and returns only rows that produced a token |
| tests | `test_chunked_prefill.py` (new), a chunk test in `test_input_batch.py`, updated budget and bad-input tests |
