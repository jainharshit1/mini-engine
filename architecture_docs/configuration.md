# Configuration: one place for every setting

Code: `config.env` (project root), `engine/config.py`.
Tests: `tests/test_config.py`, `tests/conftest.py`, `tests/test_config.env`.

## Rule

| Kind of value | Where it lives | Example |
|---|---|---|
| used by more than one file (the engine's settings) | `config.env` | `MINI_ENGINE_BLOCK_SIZE=16` |
| used by one script only | a named constant at the top of that script | `NEW_TOKENS_PER_REQUEST = 64` in `bench_batch.py` |
| a meaning, not a setting | in the code, next to what it means | `top_k=0` means "off" in `SamplingParams`; the model's shape comes from its `config.json` |

## Where a value comes from (highest priority first)

| Priority | Source | Example |
|---|---|---|
| 1 | an argument passed in code | `LLMEngine(weights, cfg, max_num_seqs=4)` (the tests do this) |
| 2 | a script's command-line flag | `python scripts/generate.py --max-len-cache 2048` |
| 3 | an environment variable with the same name | `MINI_ENGINE_DTYPE=float16 python scripts/generate.py` (Kaggle/Colab, no file edit) |
| 4 | the line in `config.env` | `MINI_ENGINE_DTYPE=auto` |

`load_settings()` reads `config.env` (or the file named by `MINI_ENGINE_CONFIG_FILE`), applies the
environment variables, and checks every value. A misspelled key, a missing key or a bad value stops
the program with a message that names the key, e.g. `MINI_ENGINE_MAX_NUM_SEQS must be >= 1, got 0`.
No extra package is needed (a small `KEY=VALUE` reader in `engine/config.py`).

## The settings

| Key in `config.env` | `Settings` field | Default | Used by |
|---|---|---|---|
| `MINI_ENGINE_MODEL_DIR` | `model_dir` | `Qwen3-0.6B` (relative = inside the project) | `load_config`, `load_weights`, `load_eos_ids`, every script's tokenizer |
| `MINI_ENGINE_DTYPE` | `dtype` (`torch_dtype`) | `auto` = `float32` on a CPU; `bfloat16` or `float16` on a GPU | `load_weights`, `BlockPool` |
| `MINI_ENGINE_DEVICE` | `device` (`torch_device`) | `auto` = the GPU if there is one | `load_weights`, `BlockPool` (architecture_docs/gpu.md) |
| `MINI_ENGINE_ATTENTION_BACKEND` | `attention_backend` | `auto` = `flashinfer` on a GPU if installed, else `torch` | `LLMEngine` -> `make_attention_backend` (architecture_docs/gpu.md) |
| `MINI_ENGINE_DECODE_GRAPH` | `decode_graph` | `auto` = on with the `flashinfer` attention, else off | `LLMEngine` -> `make_decode_graphs` (architecture_docs/gpu.md) |
| `MINI_ENGINE_PREFILL_GRAPH` | `prefill_graph` | `auto` = on when decode steps are recorded, else off | `LLMEngine` -> `make_prefill_graphs` (architecture_docs/gpu.md) |
| `MINI_ENGINE_MERGE_GPU_JOBS` | `merge_gpu_jobs` | `auto` = on on a GPU, else off | `LLMEngine` -> `make_merged_layer` (architecture_docs/gpu.md) |
| `MINI_ENGINE_PREPARE_AHEAD` | `prepare_ahead` | `auto` = on when decode steps are recorded, else off | `LLMEngine.step` (architecture_docs/gpu.md) |
| `MINI_ENGINE_ENGINE_PROCESS` | `engine_process` | `on` | `scripts/serve.py` (architecture_docs/server.md) |
| `MINI_ENGINE_MAX_NUM_SEQS` | `max_num_seqs` | 8 | `LLMEngine` -> `Scheduler`, `InputBatch` |
| `MINI_ENGINE_MAX_NUM_BATCHED_TOKENS` | `max_num_batched_tokens` | 256 | `LLMEngine` -> `Scheduler` |
| `MINI_ENGINE_MAX_WAITING` | `max_waiting` | 64 | `LLMEngine` -> `Scheduler` |
| `MINI_ENGINE_MAX_LEN_CACHE` | `max_len_cache` | 1024 | `LLMEngine`, `generate.py --max-len-cache` |
| `MINI_ENGINE_BLOCK_SIZE` | `block_size` | 16 | `LLMEngine`, `BlockPool` |
| `MINI_ENGINE_NUM_BLOCKS` | `num_blocks` | `auto` = enough for `max_num_seqs` requests of `max_len_cache` | `LLMEngine` |
| `MINI_ENGINE_ADMISSION_RESERVE_BLOCKS` | `admission_reserve_blocks` | `auto` = `max_num_seqs` | `LLMEngine` -> `Scheduler` |
| `MINI_ENGINE_ENABLE_PREFIX_CACHING` | `enable_prefix_caching` | `true` | `LLMEngine`, `BlockPool` (architecture_docs/prefix_caching.md) |
| `MINI_ENGINE_NUM_THREADS` | `num_threads` | `auto` = torch's choice | scripts, via `set_torch_threads(settings)` |
| `MINI_ENGINE_HOST` | `host` | `127.0.0.1` = this computer only | `scripts/serve.py` (architecture_docs/server.md) |
| `MINI_ENGINE_PORT` | `port` | 8000 | `scripts/serve.py`, `scripts/ask_server.py` |
| `MINI_ENGINE_API_KEYS_FILE` | `api_keys_file` | `none` = no key needed | `scripts/serve.py` |

## Script-only constants (top of each file)

| Script | Constants |
|---|---|
| `scripts/generate.py` | `DEFAULT_QUESTION`, `DEFAULT_TEMPERATURE`, `WARM_UP_NEW_TOKENS` |
| `scripts/bench_batch.py` | `NEW_TOKENS_PER_REQUEST`, `DEFAULT_BATCH_SIZES`, `RESULTS_FILE`, `QUESTIONS` |
| `scripts/bench_engine.py` | `NUM_NEW_TOKENS`, `NUM_REPEATS`, `DEFAULT_BATCH_SIZES`, prompt length limits, step budget, `VLLM_GPU_MEMORY_FRACTION` |
| `scripts/debug_ttft.py` | `QUESTION`, `NEW_TOKENS_PREFILL_RUN`, `NEW_TOKENS_STREAM_RUN`, `NUM_RUNS` |
| `scripts/serve.py` | `GRACE_SECONDS`, `WARM_UP_NEW_TOKENS` |
| `scripts/ask_server.py` | `DEFAULT_QUESTION` |
| `scripts/reference.py` | `REFERENCE_DTYPE` (always FP32: the tests compare against it), `NEW_TOKENS`, `RANDOM_PROMPT_LEN`, `OUTPUT_FILE` |

## Tests never read `config.env`

`tests/conftest.py` runs before any test file. It removes every `MINI_ENGINE_*` environment variable
and points `MINI_ENGINE_CONFIG_FILE` at `tests/test_config.env` (fixed values). So changing
`config.env` (say, `MINI_ENGINE_NUM_BLOCKS=2`) can never break a test. `tests/test_config.py`
checks that `config.env` and `tests/test_config.env` have the same keys, so a new setting must be
added to both.

## Adding a setting

1. Add a field to `Settings` and a line to `PARSER_OF_KEY` in `engine/config.py`.
2. Add the key, with a comment, to `config.env` and to `tests/test_config.env`.
3. Read it where it is used: `load_settings().new_field`, or as a `None` default that falls back to
   the setting (the pattern in `LLMEngine.__init__`).
4. Add a line to the table above.
