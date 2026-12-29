# Notes: optimization backlog

Ideas to implement after the core engine works. Each one must keep outputs identical
(greedy tokens vs Hugging Face) and should come with a before/after measurement in RESULTS.md.

---

## 1. Prefix caching: hash chain (done) and radix tree (notes for later)

**Status.** Done with a vLLM-style hash chain on Dec 25 (architecture_docs/prefix_caching.md,
tests/test_prefix_cache.py). The radix tree below is kept as a possible later comparison.

**Problem.** Many requests start with the same tokens (a shared system prompt, few-shot
examples, earlier turns of the same chat). Today each request stores and computes the KV
cache for that shared beginning again.

**Key fact.** A token's keys and values depend on the token, its position, and *every token
before it* (attention mixes earlier tokens in at every layer). So only a shared **prefix
starting at position 0** can be reused, never a matching chunk in the middle. That is exactly
the shape of a tree: a node is only valid given the whole path from the root to it.

**Design (radix tree, like SGLang's RadixAttention).**
- Root = empty sequence. Each path from the root is a token sequence that has been seen.
- Requests with the same beginning share the same path; where they diverge, the tree branches.
- Each node stores a run of tokens plus the KV-cache blocks for them ("radix" = runs of
  tokens without branching are compressed into one node).
- **Match:** a new request walks down from the root; the deepest node reached is its longest
  cached prefix, and those tokens skip prefill.
- **Insert:** after prefill/decode, add the request's new tokens as a branch.
- **Reference counts:** a node used by a running request is never evicted.
- **Eviction:** when memory runs low, evict leaves with reference count 0, least recently used first.
- Optional later: cache-aware scheduling (run requests sharing a prefix together).

**Prerequisite.** Paged KV cache (blocks + block tables). With one contiguous slot per
request, two requests cannot share part of a slot. With blocks, sharing = two block tables
pointing at the same physical blocks.

**Alternative for comparison.** vLLM hashes each full block together with the hash of the block
before it (a hash chain), which is the same tree stored implicitly in a hash table. **This is what we built.**

**How a radix tree version would be implemented (SGLang's `radix_cache.py`, mini-sglang).**
- `TreeNode`: `key` (its run of tokens), `value` (the block IDs holding their K/V), `children`
  (a dict keyed by the first page of the child's key, so choosing a child is one lookup, never a
  scan), `parent`, `lock_ref` (running requests using it), `last_access_time`.
- Node sizes are not fixed: a node is the run of tokens between two places where requests went
  different ways. With pages (our blocks of 16), keys are cut to whole pages, so nodes are
  multiples of 16 tokens.
- `match_prefix(tokens)`: walk from the root; at each node one dict lookup by the next page, then
  compare along that edge; stop at the first mismatch. Cost: O(prefix length), independent of how
  many branches exist. Returns the matched block IDs and the last node.
- `insert(tokens, block_ids)`: walk like match; if the match ends inside a node, **split** it
  (parent -> new node with the shared part -> old node with the rest), then hang the new suffix
  under it.
- `inc_lock_ref(node)` / `dec_lock_ref(node)`: walk up to the root, +1 / -1 on every node of the
  path (a request pins its whole prefix).
- `evict(num_blocks)`: repeatedly remove the least recently used **leaf** with lock_ref 0 (a heap by
  last_access_time); a parent becomes a leaf when its last child goes.
- Fitting it into our engine: `BlockPool` keeps the blocks and reference counts; the tree replaces
  `block_id_of_hash`; `find_cached_prefix` becomes `match_prefix`, `cache_full_blocks` becomes
  `insert`, eviction from the cached free list becomes `evict` on leaves.
- When it is worth it: cache-aware scheduling (longest prefix match first: the tree shows which
  waiting request shares the most), inspecting/visualizing what is cached, and token-level reuse if
  the page size is 1 (not with our 16-token blocks: then both find exactly the same blocks).

**Expected benefit.** Example: 100 requests sharing a 2,000-token system prompt, Qwen3-0.6B
in BF16 (114,688 bytes per token): about 22.9 GB of KV without sharing vs about 229 MB with
sharing, and the 2,000-token prefill is skipped for 99 of the 100 requests (large TTFT drop).

**Tests.**
- Outputs identical with and without prefix caching.
- Shared blocks are not freed while any request still uses them.
- Measure TTFT and KV memory with a shared system prompt, before and after.

---

## 2. Last layer: only compute what is used

**Observation.** In the final layer (layer 27), a token that is *not* the last token of its
request is only needed for its **key and value**: the current last token attends to them,
and future tokens will read them from the KV cache. Its K and V come from its vector
*entering* layer 27, so they do not depend on anything computed later in that layer.

For those tokens, everything after K and V in the last layer is used by nobody (no later layer,
no future token, and the LM head only uses each request's last token):
- query, QK-norm/RoPE on the query, attention scores, softmax, mixing values
- output projection W_O, residual add
- post-attention RMSNorm and the MLP

**Each request's last token still goes through the whole last layer**, because its final
vector produces the logits for the next token.

**Status.**
- [x] Skip residual add + RMSNorm + MLP for non-last tokens in the last layer
      (in `forward_batch`: in the last layer, keep `x[step.last_token_index_of_req]`; `a` already has one row per request).
- [x] Also skip queries, scores, softmax, value mixing and W_O for non-last tokens in the
      last layer (`attention_step(..., is_last_layer=True)`: still writes every token's K and V
      to the cache, but computes queries and attention only for each request's last token,
      and returns [R, hidden] instead of [N, hidden]).

**Expected saving.** Roughly 3% of prefill compute: per non-last prompt token in the last layer,
skip about 9.4M (MLP) + 2.1M (W_Q) + 2.1M (W_O) multiply-adds, out of about 440M for its whole
pass through the 28 layers, plus its attention scores.

**Reference.** llama.cpp does this: in the final layer it keeps only the rows whose outputs are
needed (`inp_out_ids`) before continuing.

**Tests.** Logits and greedy tokens identical to before; measure prefill time on a long prompt.

---

## 3. Chunk size on the GPU: neither too small nor too large

**Problem.** With chunked prefill (step (c)), a long prompt is fed in pieces. The size of a piece is
what is left of the token budget, `MINI_ENGINE_MAX_NUM_BATCHED_TOKENS` in `config.env`, after every
decoding request takes its 1 token. On the laptop CPU, step time grows almost linearly with tokens, so
the size matters little. On a GPU it must be chosen carefully in both directions.

**Too small:**
- Every step reads all the weights once. A 3,000-token prompt in many tiny chunks pays that read many
  times, while the GPU's arithmetic units sit mostly idle (the step stays memory-bound).
- Thin matrices use the GPU's matrix units (tensor cores) badly.
- More steps for the long request: its first token (TTFT) comes later, and the fixed cost of every step
  (scheduler, Python, kernel launches) is paid more often.
- Every chunk reads the K/V of all earlier chunks again in attention: more reads in total.

**Too large:**
- Step time grows, so every decoding request waits longer between two tokens (time between tokens /
  TPOT jumps): the very problem chunking is meant to fix.
- Temporary memory of a step (activations) grows with the tokens in it.

**The sweet spot.** The smallest chunk at which the GPU becomes compute-bound. Below it, extra tokens
are almost free (they ride along on the one read of the weights); above it, every extra token costs full
price and only makes the others wait. Rough estimate: a step with $N$ tokens does about $2 \cdot P \cdot N$
operations and reads about $2P$ bytes of BF16 weights ($P$ = parameters), so it does about $N$ operations
per byte read. It turns compute-bound when that passes the GPU's ratio of compute to memory speed:

$$N \gtrsim \frac{\text{peak operations per second}}{\text{memory bytes per second}}$$

H100 spec sheet: about 990 TFLOP/s (BF16, dense) / 3.35 TB/s ≈ 300, so a few hundred tokens per step.
Real numbers are lower than the spec sheet and depend on the model, so this only says where to start
looking: measure it.

**How to decide (needs the GPU: Kaggle/Colab).**
1. Sweep the budget: 128, 256, 512, 1024, 2048, 4096, 8192, with a mix of decoding requests and long prompts.
2. Measure step time vs tokens per step (find the knee where it starts growing linearly), time between
   tokens of the decoding requests (median and 99th percentile), TTFT of the long prompts, total tokens/s.
3. Pick the largest budget whose 99th-percentile time between tokens stays under a target (for example
   50 ms). Prefer multiples of 128 or 256 (GPU tile sizes).
4. Put the result in `config.env` (`MINI_ENGINE_MAX_NUM_BATCHED_TOKENS`) for that GPU and record the sweep in `results.md`.

**Optional.** A separate cap on one request's chunk, so one long prompt cannot take the whole spare budget
when several prompts are waiting (vLLM: `long_prefill_token_threshold`). It would be a new `config.env` setting.

**Reference.** Sarathi-Serve (OSDI 2024) chooses its token budget per GPU by profiling, under a latency target.

**Status.**
- [ ] Sweep and choose the budget on a GPU.

---

## 4. Server: create the cache salt and pass it to the engine

**What exists.** Prefix caching shares K/V blocks between requests with the same beginning. To stop one
user from detecting another user's cached prompts by timing (a faster first token means "this prefix
is cached"), the engine already accepts a **cache salt**:
`LLMEngine.add_request(request_id, prompt_token_ids, params, cache_salt=None)`. Requests share blocks
only if their salts match; the salt is mixed into block 0's hash and, through the hash chain, changes
every hash of the request (architecture_docs/prefix_caching.md). `None` = everyone shares one cache.

**What the server must do (built, see #5b).**
- Decide **who** sent each request: from the authenticated API key, look up the user or tenant.
- Create and keep one **secret** salt per tenant (a random value stored on the server, never sent to
  clients), e.g. `salt_of_tenant = {"acme": <random 128-bit value>, ...}`.
- Pass it on every request: `engine.add_request(..., cache_salt=salt_of_tenant[tenant])`.
- Do **not** let clients choose the salt freely: an attacker who can send the victim's salt is back in
  the victim's cache. If a client-supplied salt is ever accepted (vLLM has a `cache_salt` request field),
  it must be secret and unguessable.

**Choices to make then.**
- Granularity: one salt per tenant (users of one app still share a common system prompt) or per user
  (safest, least sharing).
- Trusted internal traffic (batch jobs, evaluations) can use `None` to share everything.

**Status.**
- [x] Engine side: `cache_salt` on `Request` and `LLMEngine.add_request`, tests in tests/test_prefix_cache.py.
- [x] Server side: `server/auth.py` maps API key -> tenant -> secret salt; `chat_completions` passes it on.

---

## 5. TO REWORK: the server and the FlashInfer attention

These two parts are first versions. Come back to both.

### 5a. FlashInfer attention backend (`engine/attention_backends.py`, architecture_docs/gpu.md)

**Status.** Runs on the RTX A5000 since Dec 26 (FlashInfer 0.6.10). Decode was 15% (1 request) to 41% (64) of vLLM's
speed: 17 of each step's 18 ms went into launching jobs from Python. Since Dec 27 pure decode steps are recorded and
replayed (`engine/decode_graph.py`): 50% (1) to 74% (64) of vLLM. Then the small jobs of a layer were merged
(`engine/merged_layer.py`): 76% (1) to 95% (64). Then the next step is launched while the GPU runs this one
(`MINI_ENGINE_PREPARE_AHEAD`): 93% (1) to 105% (64).

- [x] Run `tests/test_attention_backends.py` and `tests/test_decode_graph.py` on a GPU: nothing may be skipped.
- [x] Measure decode with and without `MINI_ENGINE_DECODE_GRAPH`.
- [x] Measure `MINI_ENGINE_MERGE_GPU_JOBS` on the GPU.
- [x] Measure `MINI_ENGINE_PREPARE_AHEAD` on the GPU.
- [ ] Merge across layers: the addition that ends a layer with the RMSNorm that starts the next one.
- [x] Measure how many steps contain a prefill with real traffic: 12% of the steps and 30% of the time (32 users), 18% and
      35% (64).
- [x] Record steps with a prefill (`engine/prefill_graph.py`).
- [x] Measure `MINI_ENGINE_PREFILL_GRAPH` on the GPU: +5.2% (32 users), +1.8% (64).
- [x] Find out why the gain with 64 users is small: dummies (3.2% of all time), GPU waiting between steps (3.0%), the
      kernel's larger groups of queries (3.5%). See architecture_docs/gpu.md.
- [ ] Measure the 11 closer sizes (`TOKEN_SIZES_TO_RECORD`).
- [ ] Decode kernel for the decoding requests of a recorded prefill step.
- [ ] Prepare steps with a prefill ahead.
- [ ] Compare answers with the `torch` backend; on a T4 also check that FP16 does not overflow.
- [ ] Benchmark `flashinfer` against `torch` and record both in `results.md`.
- [x] Measure what planning costs per step: 0.10 ms, fine.
- [ ] Choose the token budget for the GPU (#3) and size `NUM_BLOCKS=auto` from free GPU memory.
- [ ] Add our own Triton paged attention kernel as a third backend and compare.

### 5b. Server (first version built on Dec 26: `server/`, architecture_docs/server.md)

**Status.** Measured on the RTX A5000 with 1 to 64 users on Dec 28: 93% to 100% of vLLM's tokens/s
(architecture_docs/gpu.md). The engine in a process of its own: 99% (32 users) and 104% (64).

**Main idea.** `engine.step()` blocks, but requests arrive at any time. So: the server process talks to
users, the engine process runs `step()` in a loop, and they only exchange messages through two pipes.
**Only the engine loop touches `LLMEngine`**, so the scheduler and the cache need no locks and the
engine code does not change.

**Where it runs.** On the same machine as the engine, in another process: the laptop (CPU) for now, a
GPU machine later with no code change (`MINI_ENGINE_DEVICE=auto`).

| File | Contents |
|---|---|
| `server/async_engine.py` | `AsyncEngine`: `start`, `shutdown`, `generate`, `abort`, `_on_message`, `_deliver`; `RequestStream` |
| `server/engine_loop.py` | the messages, `EngineLoop`, `EngineThread` |
| `server/engine_process.py` | `EngineProcess`, `run_engine_process`, `load_engine` |
| `server/detokenizer.py` | `IncrementalDetokenizer`: `add_token`, `flush` |
| `server/schemas.py` | request and response shapes in OpenAI's format |
| `server/auth.py` | `load_api_keys`, `tenant_of_api_key` (does the server half of #4) |
| `server/app.py` | `create_app`, `chat_completions`, `to_sampling_params` |
| `scripts/serve.py`, `scripts/ask_server.py` | starts everything; asks a question |

Endpoints: `POST /v1/chat/completions` (streamed or not), `GET /v1/models`, `GET /health`.
New settings: `MINI_ENGINE_HOST` (127.0.0.1), `MINI_ENGINE_PORT` (8000), `MINI_ENGINE_API_KEYS_FILE` (none).
New packages: `fastapi`, `uvicorn`.

| Decision | Chosen | Why | Alternative |
|---|---|---|---|
| engine in a thread or a process | process since Dec 28 (first a thread) | web work cost 4% (32 users) to 6% (64) of the speed | a thread: `MINI_ENGINE_ENGINE_PROCESS=off` |
| default temperature, top-p, top-k | the model's `generation_config.json` | its authors' recommendation | fixed OpenAI-style defaults |
| Qwen3 thinking mode | off, can be turned on per request | same as `generate.py`, faster on the CPU | on |
| no API keys file | allowed only on 127.0.0.1 | never an open server on a network by accident | always require a key |
| unsupported fields (`stop` strings, `n > 1`, tools) | a clear 400 error | better than ignoring them silently | ignore them |
| cache salt | one random secret per tenant, made at startup | the KV cache is lost at shutdown too, so nothing to save | store salts on disk |

Errors: 400 bad value or prompt too long, 401 wrong key, 429 waiting queue full, 500 engine crashed
(`/health` reports it too). A user who disconnects is aborted, which frees the K/V blocks.

**Rework later.**
- [x] Thread -> process: the GPU benchmark showed that web work delays `step()`.
- [x] Measure the gain of the engine process on the GPU: +2.6% (32 users), +4.9% (64).
- [ ] `stop` strings, `n > 1`.
- [ ] `/metrics`: running and waiting requests, free blocks, prefix hit rate, TTFT, time between tokens.
- [ ] HTTPS in front when it is used over a network.
- [x] Load test with many users at once, on the GPU (up to 64).
