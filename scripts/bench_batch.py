"""Batch throughput benchmark: run 1, 2, 4, 8 requests together and measure tokens/s.

Why: a decode step is memory-bound (it reads all ~2.4 GB of weights once), so serving
several requests in the same step should raise total tokens/s almost for free.

Usage (from the repo root, the same way you run generate.py):
    python scripts/bench_batch.py                 # batch sizes 1 2 4 8, 64 new tokens each
    python scripts/bench_batch.py 1 2 4 8 16      # other batch sizes
    python scripts/bench_batch.py --save          # also append the table to results.md
    python scripts/bench_batch.py --bf16          # weights and KV cache in BF16 (default: MINI_ENGINE_DTYPE)

EOS is ignored on purpose, so every request generates exactly NEW_TOKENS_PER_REQUEST tokens and every
batch size does the same amount of work per request.
"""
import sys, time, torch
from transformers import AutoTokenizer
from engine.attention_backends import make_attention_backend
from engine.config import ROOT, describe_device, load_settings, set_torch_threads
from engine.qwen3 import load_config, load_weights, greedy_stream_batch
from engine.kv_cache import BlockPool

# used only by this script (engine-wide settings live in config.env)
NEW_TOKENS_PER_REQUEST = 64
DEFAULT_BATCH_SIZES = [1, 2, 4, 8]
RESULTS_FILE = ROOT / "results.md"
QUESTIONS = [
    "What is the capital of France?",
    "Explain what a GPU is in two sentences.",
    "Write a Python function that adds two numbers.",
    "Who wrote Romeo and Juliet?",
    "Why is the sky blue?",
    "Give three tips for learning a new language.",
    "What is the difference between a list and a tuple in Python?",
    "Describe the water cycle briefly.",
]


def run_batch(prompts, weights, cfg, max_new_tokens):
    """Run all prompts together through the engine. Returns (outputs, metrics).
    prompts: list of token-ID lists. Every request generates exactly max_new_tokens."""
    batch_size = len(prompts)
    cache = BlockPool.for_requests(cfg, num_requests=batch_size,
                                   max_len_cache=max(len(p) for p in prompts) + max_new_tokens,
                                   dtype=weights["model.embed_tokens.weight"].dtype)   # cache in the same precision
    outputs = [[] for _ in prompts]
    yield_times = []                                    # one timestamp per generated token

    stream = greedy_stream_batch(prompts, weights, cfg, cache, max_new_tokens, eos_ids=())   # starts the engine
    start = time.perf_counter()
    for req_index, token_id in stream:
        yield_times.append(time.perf_counter())
        outputs[req_index].append(token_id)

    # No EOS, so every step yields exactly batch_size tokens: step k ends at yield k * batch_size.
    step_end_times = yield_times[::batch_size]          # [max_new_tokens] one per step
    prefill_s = step_end_times[0] - start                # step 1: all prompts + first token each
    num_decode_steps = len(step_end_times) - 1
    decode_s = step_end_times[-1] - step_end_times[0]
    total_s = yield_times[-1] - start
    total_tokens = batch_size * max_new_tokens
    metrics = {
        "batch": batch_size,
        "prompt_tokens": sum(len(p) for p in prompts),
        "prefill_ms": prefill_s * 1000,
        "decode_step_ms": decode_s / num_decode_steps * 1000,          # = TPOT of every request
        "decode_tok_s": batch_size * num_decode_steps / decode_s,      # all requests together
        "total_tok_s": total_tokens / total_s,
        "cache_mb": cache.nbytes() / 1e6,
    }
    return outputs, metrics


def main():
    args = sys.argv[1:]
    save = "--save" in args
    settings = load_settings()
    set_torch_threads(settings)
    dtype = torch.bfloat16 if "--bf16" in args else settings.torch_dtype
    dtype_name = {torch.float32: "FP32", torch.bfloat16: "BF16", torch.float16: "FP16"}[dtype]
    batch_sizes = [int(a) for a in args if a.isdigit()] or DEFAULT_BATCH_SIZES
    assert max(batch_sizes) <= len(QUESTIONS), f"at most {len(QUESTIONS)} prompts available"

    cfg, weights = load_config(), load_weights(dtype=dtype)
    tok = AutoTokenizer.from_pretrained(str(settings.model_dir))
    prompts = [tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False))
               for q in QUESTIONS]

    with torch.inference_mode():
        run_batch(prompts[:1], weights, cfg, 4)          # warm-up (not measured; compiles GPU kernels)

    small_cache = BlockPool(cfg, num_blocks=1, max_len_cache=1, dtype=dtype)
    backend_name = make_attention_backend(settings.attention_backend, cfg, small_cache).name
    setup = f"{describe_device(settings.torch_device)}, {dtype_name}, attention: {backend_name}"
    print(f"{setup},  {NEW_TOKENS_PER_REQUEST} new tokens per request, "
          f"EOS ignored")
    rows, first_output = [], None
    for batch_size in batch_sizes:
        with torch.inference_mode():
            outputs, m = run_batch(prompts[:batch_size], weights, cfg, NEW_TOKENS_PER_REQUEST)
        if first_output is None:
            first_output = outputs[0]
        same = "yes" if outputs[0] == first_output else "NO"   # request 0 must not change with batch size
        rows.append(f"| {m['batch']} | {m['prompt_tokens']} | {m['prefill_ms']:.0f} | {m['decode_step_ms']:.1f} "
                    f"| {m['decode_tok_s']:.2f} | {m['total_tok_s']:.2f} | {m['cache_mb']:.1f} | {same} |")
        print(f"batch {batch_size}: decode step {m['decode_step_ms']:.1f} ms, "
              f"decode {m['decode_tok_s']:.2f} tok/s, total {m['total_tok_s']:.2f} tok/s, "
              f"request 0 unchanged: {same}")

    header = ("| Batch | Prompt tokens (all) | Prefill step (ms) | Decode step (ms) "
              "| Decode tok/s (all) | Total tok/s | KV cache (MB) | Request 0 same as batch 1 |\n"
              "|---|---|---|---|---|---|---|---|")
    table = header + "\n" + "\n".join(rows)
    print("\n" + table)

    if save:
        section = (f"\n\n## Batch throughput ({setup}, greedy, {NEW_TOKENS_PER_REQUEST} new tokens per request, "
                   f"EOS ignored)\n\n{table}\n")
        with open(RESULTS_FILE, "a", encoding="utf-8") as f:
            f.write(section)
        print(f"\nappended to {RESULTS_FILE.name}")


if __name__ == "__main__":
    main()
