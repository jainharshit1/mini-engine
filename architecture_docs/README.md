# Architecture

How mini-engine is designed, with every diagram and flow in one place. To install and run it, see the
[main README](../README.md).

## Where to read what

| Document | What it explains |
|---|---|
| this page | the whole system on one page |
| [scheduling.md](scheduling.md) | life of a request, one engine step, who runs in each step (flowcharts) |
| [chunked_prefill.md](chunked_prefill.md) | feeding a long prompt in pieces |
| [paged_kv_cache.md](paged_kv_cache.md) | K/V blocks, giving them on demand, preemption |
| [prefix_caching.md](prefix_caching.md) | sharing K/V between requests with the same beginning, cache salt |
| [gpu.md](gpu.md) | device support, the two attention backends |
| [server.md](server.md) | the HTTP server, its two processes, API keys, errors |
| [configuration.md](configuration.md) | every setting |
| [../NOTES.md](../NOTES.md) | decisions with their reasons, and what is left to rework |

## 1. The whole system

```mermaid
flowchart TD
    U["Users: any OpenAI client, ask_server.py"] <-->|HTTP| APP
    subgraph S["server/ (server process)"]
        APP["app.py + auth.py<br/>check key, chat template, tokenize"]
        DET["detokenizer.py<br/>tokens to text"]
    end
    subgraph Q["messages between the processes"]
        CQ["pipe to the engine<br/>add, abort"]
        OQ["pipe to the server<br/>one message per step"]
    end
    subgraph E["engine/ (engine process)"]
        ENG["LLMEngine.step()"]
        SCH["Scheduler<br/>who runs, how many tokens"]
        BAT["InputBatch<br/>one table row per running request"]
        MOD["qwen3.py: forward_batch()<br/>28 layers"]
        ATT["attention backend<br/>torch or flashinfer"]
        SAM["sampler.py"]
        POOL[("BlockPool<br/>K/V blocks, ref counts, hashes")]
    end
    APP --> CQ --> ENG
    ENG --> OQ --> DET --> APP
    ENG --> SCH
    ENG --> BAT
    ENG --> MOD
    ENG --> SAM
    MOD --> ATT
    SCH <--> POOL
    ATT <--> POOL
```

`server/` imports `engine/`, never the other way round. The scripts `generate.py` and `bench_batch.py` use the
engine directly, without the server.

![The two processes and their pipes](assets/server_two_processes.svg)

## 2. One engine step

$R$ = running requests, $N$ = tokens in this step (1 per decoding request, a chunk per prefilling one).

```mermaid
flowchart LR
    A["schedule()<br/>tokens per request,<br/>blocks, preemption"] --> B["prepare()<br/>flat token list [N]"]
    B -->|"to the device"| C["forward_batch()<br/>logits [R, 151936]"]
    C --> D["sample()<br/>next IDs [R]"]
    D -->|"back to the CPU"| F["append_tokens()<br/>register full blocks"]
    F --> G["finish check<br/>free blocks, condense()"]
    G -->|"next step"| A
```

Everything except `forward_batch()` and `sample()` stays on the CPU, also on a GPU machine.
Details: [scheduling.md](scheduling.md), [gpu.md](gpu.md).

## 3. Life of a request

```mermaid
stateDiagram-v2
    [*] --> WAITING: accepted by add_request
    WAITING --> RUNNING: admitted (cached prefix reused, blocks for the first chunk)
    RUNNING --> RUNNING: prompt chunk, or 1 new token
    RUNNING --> WAITING: preempted (blocks freed, tokens kept, front of the queue)
    RUNNING --> FINISHED: eos, stop, length, or the user left
    WAITING --> FINISHED: the user left
    FINISHED --> [*]
```

## 4. Life of a K/V block

```mermaid
stateDiagram-v2
    EMPTY: free and empty
    USED: in use (ref count 1 or more)
    CACHED: free but cached (ref count 0, hash kept)
    [*] --> EMPTY
    EMPTY --> USED: given to a request (handed out first)
    USED --> USED: another request shares it (+1) or lets go (-1)
    USED --> CACHED: last user lets go, block is full and registered
    USED --> EMPTY: last user lets go, block has no hash
    CACHED --> USED: a new request has the same prefix
    CACHED --> USED: evicted for other tokens (only when no empty block is left, oldest first)
```

A block holds 16 positions. Position $p$ of a request is in row
`block_table[p // 16] * 16 + p % 16` of the pool. Details: [paged_kv_cache.md](paged_kv_cache.md),
[prefix_caching.md](prefix_caching.md).

## 5. The whiteboard and the tensor atlas

Both follow one example step with block size 16: request A prefills 5 tokens (block 7), B decodes at position 37
(blocks 0, 2, 6), C decodes at position 12 (block 3). Updated to the current engine on Dec 26, 2026.

| Drawing | Shows |
|---|---|
| [1 · Engine loop](assets/whiteboard/1_engine_loop.png) | one engine step, from waiting requests to streamed tokens |
| [2 · One step through the model](assets/whiteboard/2_one_step_through_the_model.png) | every shape in the 28 layers |
| [3 · Attention and KV cache](assets/whiteboard/3_attention_and_kv_cache.png) | attention inside one layer, and which blocks it reads |
| [4 · Persistent batch](assets/whiteboard/4_persistent_batch.png) | `prepare()`, `append_tokens()`, `condense()` |
| [5 · Server](assets/whiteboard/5_server.png) | the server and the engine loop with their messages (drawn when both were threads of one process) |
| [tensor_atlas.html](assets/tensor_atlas.html) | every tensor of the step drawn cell by cell (download it and open it in a browser) |

![One engine step through the model, with shapes](assets/whiteboard/2_one_step_through_the_model.png)

![Attention with the KV cache, inside one layer](assets/whiteboard/3_attention_and_kv_cache.png)
