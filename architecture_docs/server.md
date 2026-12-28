# The server

Code: `server/` (next to `engine/`), `scripts/serve.py`, `scripts/ask_server.py`.
Tests: `tests/test_server.py`, `tests/test_engine_process.py`.

`server/` imports `engine/`, never the other way round: the engine still works alone in scripts and benchmarks.

## Run it

```
pip install -e ".[dev]"                          # once: fastapi, uvicorn, and the new server package
python scripts/serve.py                          # terminal 1: loads the model once, then waits for requests
python scripts/ask_server.py "What is a GPU?"    # terminal 2
```

Any OpenAI client works too (`pip install openai`):

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
answer = client.chat.completions.create(model="Qwen3-0.6B", messages=[{"role": "user", "content": "Hi"}])
print(answer.choices[0].message.content)
```

`http://127.0.0.1:8000/docs` shows a page where requests can be tried in the browser.

## Two processes

`LLMEngine.step()` blocks, but users come and go at any moment. So the engine runs on its own, and the server only
exchanges messages with it. Since Dec 28 it has its own **process**, because one Python process runs one thread's
Python code at a time: turning 64 tokens into text and JSON held the engine up between its steps. Measured before the
split (ShareGPT, 1,000 requests, RTX A5000): 4,752 tokens/s without and 4,553 with the server for 32 users (-4%),
6,365 and 5,958 for 64 (-6%). The split won back about 70% of that (Dec 28): 4,589 ->
4,709 tokens/s for 32 users (+2.6%) and 5,950 -> 6,241 for 64 (+4.9%).

```
Process 1: server                             Process 2: engine
HTTP, text -> tokens                          EngineLoop: scheduler, KV cache, GPU, sampling
tokens -> text, JSON       --- commands -->   the only code that touches LLMEngine, so no locks
sends the answers          <-- messages ---   one message per step, with everybody's new token
```

| Direction | Messages |
|---|---|
| server -> engine | `AddCommand`, `AbortCommand`, `ShutdownCommand` |
| engine -> server | `EngineReady` (first), `RequestAccepted`, `RequestRejected`, `StepOutputs`, `EngineStopped` (last) |

The engine loop: apply all commands, run one step, send its tokens, repeat. With no work it sleeps until a command
arrives. A new request therefore waits for at most the step that is running.

| Thread | In | Does |
|---|---|---|
| event loop | server | everything for the users; owns `stream_of_request` |
| `receiver` | server | reads the pipe, hands each message to the event loop |
| main | engine | `EngineLoop.run()` |
| `sender` | engine | writes to the pipe, so a slow server never holds the engine up |

| When | What happens |
|---|---|
| the engine raises, or its process dies | every user gets an error, `/health` answers 503 |
| the server process dies, even by `kill -9` | the engine's pipe closes and it ends: the GPU memory is not left taken |
| Ctrl+C | both processes get it; the engine ignores it and waits for the server's `ShutdownCommand` |
| a user leaves | the request is aborted; tokens already on their way are dropped |
| the model cannot be loaded | `serve.py` ends with the reason |

`MINI_ENGINE_ENGINE_PROCESS=off` runs the same `EngineLoop` in a thread of the server process (`EngineThread`), as before
the split. The tests use it to look inside the engine, and it allows a comparison.

## Files

| File | Contents |
|---|---|
| `async_engine.py` | `AsyncEngine`, `RequestStream`: the server's side of the bridge. Knows nothing about HTTP or text |
| `engine_loop.py` | `EngineLoop`, the messages, and `EngineThread` |
| `engine_process.py` | `EngineProcess`, `run_engine_process`, `load_engine` |
| `detokenizer.py` | `IncrementalDetokenizer`: holds text back while a character is incomplete (emoji, Hindi) |
| `schemas.py` | `ChatCompletionRequest` and the shapes of the answers |
| `auth.py` | API key -> `Tenant` (name, secret cache salt) |
| `app.py` | `create_app`: the addresses and the error messages |

## Addresses

| Address | Answer |
|---|---|
| `POST /v1/chat/completions` | OpenAI's format, `stream` true or false |
| `GET /v1/models` | the model served |
| `GET /health` | 200 while the engine runs, 503 after it stopped (no key needed) |

Fields: `model`, `messages` (system, user, assistant; text only), `stream`, `stream_options.include_usage`,
`max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `seed`, and the extras `top_k`, `ignore_eos`,
`chat_template_kwargs.enable_thinking` (off by default). Sampling fields that are not sent come from the
model's `generation_config.json`. Fields we do not support are refused, unless they are switched off (`n: 1`, `stop: null`).

## Errors

| Status | When |
|---|---|
| 400 | wrong or unsupported field, prompt or `max_tokens` too long |
| 401 | missing or wrong API key |
| 404 | another model name |
| 429 | `MINI_ENGINE_MAX_WAITING` requests already waiting |
| 500 | the engine crashed. Users only see "the engine crashed"; the details are in the server's log |

After a crash the server does not restart the engine by itself: restart `serve.py`.
If it crashes in the middle of a streamed answer, the error comes as a last message, because the status
code 200 was already sent.

## When a user leaves

Both kinds of answers notice a disconnect: the request is aborted and its K/V blocks go back to the pool.

## API keys and tenants

```
# api_keys.env (git ignores this name; never commit keys)
acme=a-long-random-key
zoo=another-long-random-key
```

Set `MINI_ENGINE_API_KEYS_FILE=api_keys.env`. Every tenant gets a random secret cache salt at startup, so
tenants never share cached blocks (architecture_docs/prefix_caching.md). To make a key:
`python -c "import secrets; print(secrets.token_urlsafe(32))"`.

Without a keys file the server starts only on `127.0.0.1`. To let other computers connect, set
`MINI_ENGINE_HOST=0.0.0.0` **and** a keys file. The connection is plain HTTP: on an untrusted network put
something that adds HTTPS in front (nginx, Caddy), or the keys can be read on the way.

## Stopping

Ctrl+C: no new requests, running answers get `GRACE_SECONDS` (5), then the engine ends after its current step.

## Known limits

NOTES #5b has the list to rework: `stop` strings, `n > 1`, `/metrics`, load test.
