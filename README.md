# mini-engine

An LLM inference engine written from scratch in PyTorch, with an OpenAI-compatible server. It runs
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and serves many users at once, using the same core
ideas as vLLM. No `transformers` model code: that library only provides the tokenizer.

## What it does

| Feature | In one line |
|---|---|
| Continuous batching | requests join and leave the batch between any two steps |
| Paged KV cache | memory is given in small blocks, only when a request needs them |
| Preemption | when memory runs out, the newest request is paused and recomputed later |
| Chunked prefill | a long prompt is fed in pieces, so other users keep getting tokens |
| Prefix caching | requests that start the same share K/V blocks, separately for each tenant |
| Batched sampling | temperature, top-k, top-p and seed, different for every request |
| Attention backends | plain PyTorch, or FlashInfer's paged attention kernels on a GPU |
| Server | OpenAI's chat format, streaming, API keys; a user who leaves frees their memory |

## Results

Qwen3-0.6B in BF16 on one NVIDIA RTX A5000, against vLLM 0.26.0 on the same machine. Both servers got the same 1,000
ShareGPT requests from vLLM's own benchmark tool, with greedy decoding. Averages of 2 runs (Dec 28, 2026):

| Users | Tokens/s, mini-engine | vLLM | Share | Median time to first token | vLLM |
|---|---|---|---|---|---|
| 32 | 4,893 | 4,752 | 103% | 24.8 ms | 38.0 ms |
| 64 | 6,172 | 6,003 | 103% | 34.7 ms | 50.5 ms |

What made it fast on the GPU (the engine alone, decode tokens/s, 256 new tokens per request):

| Requests | Jobs launched one by one | + recorded steps (CUDA graphs) | + merged jobs (`torch.compile`) | + next step prepared ahead | vLLM |
|---|---|---|---|---|---|
| 1 | 56 | 183 | 277 | 341 | 366 |
| 64 | 3,257 | 5,938 | 7,581 | 8,402 | 7,968 |

This is one small model on one GPU; with a single request vLLM is still faster. How each step works, and all numbers:
[architecture_docs/gpu.md](architecture_docs/gpu.md). What is left to do: [NOTES.md](NOTES.md).

## Install

Python 3.10 or newer (3.11+ for the GPU option). In the project folder:

```
python -m venv .venv
.venv\Scripts\activate                # Linux: source .venv/bin/activate
pip install -e ".[dev]"
hf download Qwen/Qwen3-0.6B --local-dir Qwen3-0.6B
```

## Ask one question, without the server

```
python scripts/generate.py "What is a GPU?"
python scripts/generate.py "Tell me a story" --temperature 0.8 --seed 1 --max-tokens 200
```

## Run the server

**1. Start it** and leave it running. It loads the model once, then waits for requests:

```
python scripts/serve.py
```

It is ready when it prints `Uvicorn running on http://127.0.0.1:8000`. Ctrl+C stops it.

**2. Ask something**, from a second terminal:

```
python scripts/ask_server.py "What is a GPU?"
```

To see continuous batching, ask another question from a third terminal while the first answer is still being written.

**Other ways to use it**

- In the browser: open `http://127.0.0.1:8000/docs` and try requests there.
- With OpenAI's Python client (`pip install openai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
for chunk in client.chat.completions.create(model="Qwen3-0.6B", stream=True,
                                            messages=[{"role": "user", "content": "What is a GPU?"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

| Address | Purpose |
|---|---|
| `POST /v1/chat/completions` | ask a question, streamed or all at once |
| `GET /v1/models` | which model is served |
| `GET /health` | is the engine running? |

### Let other computers connect

By default only your own computer can connect. To change that:

1. Make a key: `python -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Put it in a file `api_keys.env` in the project folder, one line per user or team: `alice=the-key`. Git ignores this file.
3. In `config.env`: `MINI_ENGINE_API_KEYS_FILE=api_keys.env` and `MINI_ENGINE_HOST=0.0.0.0`
4. Clients send the key: `ask_server.py --api-key the-key --url http://<server address>:8000 "Hi"`

Without a keys file the server refuses to start on any other address than your own computer. The connection
is plain HTTP, so on a network you do not trust, put something with HTTPS in front of it.

### If something goes wrong

| Message | Meaning |
|---|---|
| `No module named 'server'` | run `pip install -e ".[dev]"` again |
| `cannot reach http://127.0.0.1:8000` | `serve.py` is not running, or has not finished loading |
| 400 | a wrong or unsupported field, or a prompt that is too long; the message says which |
| 401 | missing or wrong API key |
| 429 | too many requests are waiting: try again later |
| 500, `the engine crashed` | details are in the server's terminal; restart `serve.py` |

## Run on a GPU

Linux with an NVIDIA GPU. The code is the same; `config.env` picks the GPU by itself (`auto`).

```
pip install -e ".[dev,gpu]"                              # driver with CUDA 13; for CUDA 12 see gpu.md below
flashinfer download-kernels --mode minimal
python -m pytest -q tests/test_attention_backends.py tests/test_decode_graph.py tests/test_prefill_graph.py tests/test_merged_layer.py tests/test_prepare_ahead.py     # nothing should be skipped
python scripts/bench_engine.py mini
```

Details: [architecture_docs/gpu.md](architecture_docs/gpu.md).

## Settings

Everything is in [`config.env`](config.env), with a comment on each line. The ones you are most likely to change:

| Setting | Default | Meaning |
|---|---|---|
| `MINI_ENGINE_DEVICE` | `auto` | `cpu` or `cuda` |
| `MINI_ENGINE_DECODE_GRAPH` | `auto` | on a GPU: record the decode step at startup, much less waiting for Python |
| `MINI_ENGINE_PREFILL_GRAPH` | `auto` | the same for steps that contain a prefill |
| `MINI_ENGINE_MERGE_GPU_JOBS` | `auto` | on a GPU: fewer, bigger GPU jobs per layer (`torch.compile`) |
| `MINI_ENGINE_PREPARE_AHEAD` | `auto` | on a GPU: launch the next decode step while this one still runs |
| `MINI_ENGINE_ENGINE_PROCESS` | `on` | server: the engine in a process of its own |
| `MINI_ENGINE_MAX_NUM_SEQS` | 8 | requests running at once |
| `MINI_ENGINE_MAX_LEN_CACHE` | 1024 | longest prompt + answer, in tokens |
| `MINI_ENGINE_MAX_NUM_BATCHED_TOKENS` | 256 | most tokens in one step |
| `MINI_ENGINE_PORT` | 8000 | the server's port |

An environment variable with the same name wins over the file. All settings:
[architecture_docs/configuration.md](architecture_docs/configuration.md).

## Tests and benchmarks

```
python scripts/reference.py           # once: Hugging Face's outputs, which tests/test_qwen3.py compares with
python -m pytest -q                   # tests that need a GPU are skipped without one
python scripts/bench_batch.py         # tokens per second with 1, 2, 4 and 8 requests together
python scripts/bench_engine.py mini   # the engine alone on ShareGPT prompts, to compare with vLLM
```

First result, one request on a laptop CPU in FP32: the KV cache cut the time per token from 224 ms to 90 ms
(2.5 times faster) with the same output. CPU measurements: [results.md](results.md); GPU: [architecture_docs/gpu.md](architecture_docs/gpu.md).

## Folders

```
engine/               the inference engine
server/               the HTTP server around it
scripts/              generate, serve, ask_server, benchmarks
tests/                the tests (most use a tiny random model and take seconds)
architecture_docs/    how it all works, with diagrams
config.env            the settings
NOTES.md              design decisions and what is left to do
results.md            first measurements, on a CPU
```

**Start with [architecture_docs/README.md](architecture_docs/README.md)** to understand the design.

## Limits

One model (Qwen3-0.6B), one device, text only. Not supported yet: quantization, several GPUs, speculative decoding,
`stop` strings, `n > 1`, tools.
