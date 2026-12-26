# Scheduling: how requests get into each step

Code: `engine/request.py`, `engine/scheduler.py`, `engine/llm_engine.py`.
Tests: `tests/test_scheduler.py`, `tests/test_preemption.py`.

The model code (`prepare()` → `forward_batch` → `sample()`) never changes. Scheduling only
decides **which requests are rows of the InputBatch table in each step**, and **when they
join or leave**. This is continuous batching: requests join and leave between steps instead
of the whole batch starting and finishing together.

## 1. The pieces

| Piece | Holds | Job |
|---|---|---|
| `Request` | `request_id`, `prompt_token_ids` (token IDs, not text), `params` (SamplingParams, `max_tokens` filled in), `output_token_ids`, `status`, `finish_reason`, `arrival_time`, `generator`, `num_preemptions` | one user request from arrival to finish; keeps everything that must survive a preemption |
| `Scheduler` | `waiting` (deque, oldest first), `running` (dict, admission order), `requests` (dict, all unfinished), `max_num_seqs`, `max_num_batched_tokens`, `max_waiting`, `admission_reserve_blocks` | decides who runs in each step and with how many tokens (the plan) |
| `LLMEngine` | weights, `BlockPool`, `InputBatch`, `Scheduler` | `add_request`, `abort_request`, `step` |

Limits, all fixed when the engine starts (set in `config.env`, see architecture_docs/configuration.md):

| Limit | Counts | Protects |
|---|---|---|
| `max_num_seqs` | requests running at once | rows of the InputBatch table |
| `num_blocks` (BlockPool) | KV-cache blocks of `block_size` positions | KV-cache memory (see architecture_docs/paged_kv_cache.md) |
| `max_num_batched_tokens` | tokens processed in one step | step time (every request in a step waits for the whole step) and temporary memory |
| `max_len_cache` | positions one request may use (prompt + output - 1) | the model's trained length, and "one request alone always fits the pool" |
| `admission_reserve_blocks` | free blocks kept back when admitting while others run | running requests can keep growing without being preempted |

## 2. Life of one request

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request (checked, then appended to the back of waiting)
    WAITING --> RUNNING: schedule() admits it (blocks allocated, row added to InputBatch)
    WAITING --> FINISHED: abort_request (removed from waiting)
    RUNNING --> RUNNING: step() produces 1 token
    RUNNING --> WAITING: preempted (blocks and row freed, tokens kept, front of waiting)
    RUNNING --> FINISHED: length / eos / stop / abort (blocks freed, row removed)
    FINISHED --> [*]
```

| Status | Where it lives | Owns KV-cache blocks? | In the InputBatch table? |
|---|---|---|---|
| `WAITING` | `scheduler.waiting` (new: back; preempted: front) | no | no |
| `RUNNING` | `scheduler.running` | yes | yes, one row |
| `FINISHED` | nowhere in the engine (returned to the caller) | no | no |

## 3. One engine step: `LLMEngine.step()`

```mermaid
flowchart TD
    S([step called]) --> SCH["scheduler.schedule()<br/>phase 1: grow running requests (preempt newest if short)<br/>phase 2: admit waiting requests that fit<br/>returns the plan num_tokens_to_run_of_req"]
    SCH --> EMPTY{"any running requests?"}
    EMPTY -- no --> R0([return empty list])
    EMPTY -- yes --> PREP["batch.prepare()<br/>flat token list: step_inp_tok_ids, position_of_token, cache_slot_of_token"]
    PREP --> FWD["forward_batch()<br/>logits: one row per running request"]
    FWD --> SAMP["sample()<br/>next token of every running request"]
    SAMP --> APP["batch.append_tokens(next_ids)<br/>next_ids.tolist() once"]
    APP --> DEC["finish decision for ALL rows at once (tensors)<br/>reason_code: 0 running, 1 length, 2 eos, 3 stop"]
    DEC --> REC["for every row (Python lists, cheap):<br/>append the token to request.output_token_ids<br/>add a RequestOutput"]
    REC --> FIN["for finished rows only:<br/>scheduler.finish_request()<br/>free blocks, remove row (leaves a hole)"]
    FIN --> COND["batch.condense()<br/>fill the holes before the next step"]
    COND --> R1([return the RequestOutputs])
```

## 4. Who runs this step: `Scheduler.schedule()`

Runs once at the start of every step and returns the step's **plan**,
`num_tokens_to_run_of_req = {request_id: tokens it runs in this step}`. The plan lives for one step only;
`waiting` and `running` live across steps. Details of phase 1 (the block formula and the choice of
victims) are in architecture_docs/paged_kv_cache.md; how the token budget is split into prompt chunks is in
architecture_docs/chunked_prefill.md.

```mermaid
flowchart TD
    A([schedule called]) --> P1["Phase 1: _grow_running_requests()<br/>for every running request (tensors, oldest first):<br/>n = _split_token_budget(): 1 each, the rest to prompt chunks<br/>u = ceil((c + n) / block_size) - h"]
    P1 --> F1{"sum of u <= free blocks?"}
    F1 -- yes --> G1["give the blocks (only requests with u > 0)<br/>plan[id] = n for every running request"]
    F1 -- no --> V1["_num_requests_that_fit(): largest m with<br/>needs of the oldest m <= free + blocks of the rest"]
    V1 --> V2["_preempt() the newest R - m, newest first:<br/>free blocks, remove row, keep tokens,<br/>waiting.appendleft()"]
    V2 --> V3["give the survivors their blocks<br/>batch.condense()"]
    V3 --> Z([return the plan<br/>no admissions in this step])
    G1 --> C{"waiting queue empty?"}
    C -- yes --> Z2([return the plan])
    C -- no --> D["Phase 2 (while budget left >= 1): req = waiting[0]<br/>look only, do not remove<br/>L = len(prompt + outputs so far)<br/>hit = cached prefix (whole blocks, at most L - 1)<br/>first chunk n = min(L - hit, budget left)"]
    D --> E{"len(running) >= max_num_seqs?<br/>no free table row"}
    E -- yes --> BR["break<br/>req stays at the front, tried again next step"]
    E -- no --> R{"anyone running?"}
    R -- no --> ADM
    R -- yes --> K{"blocks for n + admission_reserve_blocks<br/>> free blocks?"}
    K -- yes --> BR
    K -- no --> ADM["waiting.popleft()<br/>block_ids = cache.allocate_blocks(id, n)<br/>batch.add(id, tokens, block_ids, params,<br/>num_prompt_tokens, generator, num_tokens_to_run=n)<br/>status = RUNNING, running[id] = req<br/>plan[id] = n, budget -= n"]
    ADM --> C
    BR --> Z2
```

With nobody running, the front request is admitted without the reserve: there is nobody to protect.
A prompt longer than the budget left is admitted with a first chunk; phase 1 of the next steps feeds the
rest (chunked prefill, architecture_docs/chunked_prefill.md).
With prefix caching on, the request starts after its cached prefix (architecture_docs/prefix_caching.md).

Why `break` instead of trying the next request: skipping ahead to smaller requests could make
a big request wait forever (starvation). With `break`, first come first served is kept.

What carries over between steps and what is rebuilt:

| Thing | Across steps |
|---|---|
| `waiting`, `running`, `requests`, the BlockPool's free blocks, InputBatch | kept (attributes of long-lived objects) |
| the plan `num_tokens_to_run_of_req`, `budget` | rebuilt at every `schedule()` call |

A request that did not fit is simply still at the front of `waiting`. Between two calls,
finished requests free their blocks and rows, so the next `schedule()` sees more room.

## 5. Who talks to the engine

```mermaid
sequenceDiagram
    participant Client
    participant Server as Server (AsyncEngine)
    participant Engine as LLMEngine
    participant Sched as Scheduler
    Client->>Server: prompt text
    Server->>Server: chat template + tokenizer give token IDs
    Server->>Engine: add_request(id, prompt_token_ids, params)
    Engine->>Sched: add_request(Request), appended to waiting
    loop every step
        Server->>Engine: step()
        Engine->>Sched: schedule()
        Engine->>Engine: prepare, forward_batch, sample
        Engine-->>Server: RequestOutputs (one new token per running request)
        Server-->>Client: stream the new token
    end
    Client--xServer: closes the tab
    Server->>Engine: abort_request(id)
    Engine->>Sched: remove from waiting, or free blocks and row
```

The server notices a user leaving (closed connection, timeout); the engine only frees the
resources, between steps.

## 6. Example: 2 table rows, budget 16 (blocks to spare)

| Step | Arrived before the step | schedule() | Tokens in the step | After the step |
|---|---|---|---|---|
| 1 | A (prompt 10) | budget 16, admit A, budget 6 | A prefill 10 = **10** | |
| 2 | B (prompt 6), C (prompt 4) | budget 16 - 1 = 15, admit B, budget 9; C: no free row, break | A 1 + B 6 = **7** | |
| 3 to 5 | | C: no free row | A 1 + B 1 = **2** | step 5: A reaches max_tokens, row and blocks freed |
| 6 | | budget 16 - 1 = 15, admit C, budget 11 | B 1 + C 4 = **5** | |

Flat token list of step 2 (`num_scheduled_tokens` = 7):

| token index | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| request | A | B | B | B | B | B | B |
| kind | decode | prefill | prefill | prefill | prefill | prefill | prefill |

## 7. Checks

At startup (`LLMEngine.__init__`, `ValueError`):

| Check | Why |
|---|---|
| `max_num_batched_tokens >= max_num_seqs` | each running request needs at least 1 token per step |
| `max_len_cache` <= rows of the RoPE table (the model's `max_position_embeddings`) | positions past it were never trained (and the table ends) |
| pool has at least `ceil(max_len_cache / block_size)` blocks | one request alone always fits, so the engine always makes progress (and preemption always ends) |

On user input (`ValueError` in `add_request`):

| Check | Why |
|---|---|
| request ID already in use | `requests` and `running` are keyed by ID |
| empty prompt | nothing to prefill |
| prompt alone fills `max_len_cache` | no room for even one new token |
| `max_tokens` > `max_len_cache - prompt + 1` | longer than one request may ever be (the final token is never cached) |
| `waiting` already holds max_waiting requests | overload protection (`QueueFullError`, the engine's "HTTP 429") |

`max_tokens=None` is filled in as `max_len_cache - prompt + 1` on a **copy** of the params (the caller
may share one SamplingParams between prompts of different lengths).

## 8. Length limits: `max_len_cache` and `max_tokens`

| Limit | Set by | Where | Counts |
|---|---|---|---|
| `max_position_embeddings` (40,960 for Qwen3-0.6B) | the model | `config.json`, RoPE table rows | positions the model was trained on |
| `max_len_cache` (default 1024) | the engine operator, at startup | `config.env` `MINI_ENGINE_MAX_LEN_CACHE`, `LLMEngine(...)`, `generate.py --max-len-cache` | prompt + output - 1, for every request |
| `max_tokens` (default None) | the client, per request | `SamplingParams`, `generate.py --max-tokens` | output only |

$$\text{prompt} + \texttt{max\_tokens} - 1 \;\le\; \texttt{max\_len\_cache} \;\le\; \texttt{max\_position\_embeddings}$$

Two settings because they count different things (total vs output only) and are chosen by different
people. Other engines keep the same pair: vLLM `--max-model-len` and `max_tokens`; Ollama `num_ctx` and
`num_predict`; llama.cpp `--ctx-size` and `--n-predict` (default -1 = no limit). A user who sets
nothing gets "run until EOS or until the context is full".

## 9. Not handled yet

| Gap | Comes with |
|---|---|
| detecting a user who left | the server |
