import argparse, time, torch
from engine.attention_backends import make_attention_backend
from transformers import AutoTokenizer
from engine.config import describe_device, load_settings, set_torch_threads
from engine.qwen3 import load_config, load_weights, forward, load_eos_ids, greedy_stream, generate_stream
from engine.kv_cache import BlockPool
from engine.sampling_params import SamplingParams

# used only by this script (engine-wide settings live in config.env)
DEFAULT_QUESTION = "What is the capital of France?"
DEFAULT_TEMPERATURE = 0.0          # greedy, so a run is repeatable
WARM_UP_NEW_TOKENS = 2             # one prefill step + one decode step: every GPU kernel is compiled before timing


def warm_up(prompt, weights, cfg):
    """Run a short request that is not timed. The first use of a GPU kernel compiles or loads it (FlashInfer
    can take minutes the very first time on a machine), which must not count as time to first token."""
    cache = BlockPool.for_requests(cfg, num_requests=1, max_len_cache=len(prompt) + WARM_UP_NEW_TOKENS)
    params = SamplingParams(temperature=0.0, max_tokens=WARM_UP_NEW_TOKENS)
    for _ in generate_stream([prompt], params, weights, cfg, cache):
        pass


def main():
    settings = load_settings()
    set_torch_threads(settings)
    parser = argparse.ArgumentParser(description="Generate an answer with the mini engine.")
    parser.add_argument("question", nargs="*", help="the question (default: capital of France)")
    parser.add_argument("--no-cache", action="store_true", help="reference path without KV cache (greedy only)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="0 = greedy (default)")
    parser.add_argument("--top-p", type=float, default=1.0, help="1 = off (default)")
    parser.add_argument("--top-k", type=int, default=0, help="0 = off (default)")
    parser.add_argument("--seed", type=int, default=None, help="fix the randomness")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="most new tokens (default: no limit of its own, run until EOS or --max-len-cache)")
    parser.add_argument("--max-len-cache", type=int, default=settings.max_len_cache,
                        help=f"most positions (prompt + output) one request may use "
                             f"(default from config.env: {settings.max_len_cache})")
    args = parser.parse_args()
    use_cache = not args.no_cache
    question = " ".join(args.question) or DEFAULT_QUESTION
    try:
        params = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                max_tokens=args.max_tokens, seed=args.seed)
    except ValueError as e:
        parser.error(str(e))
    if not use_cache and not params.is_greedy:
        parser.error("--no-cache runs the greedy reference path; drop --temperature or the --no-cache flag")

    cfg, weights = load_config(), load_weights()
    tok = AutoTokenizer.from_pretrained(str(settings.model_dir))  # text <-> IDs only
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    device = settings.torch_device
    input_ids = torch.tensor([tok.encode(text)], device=device)    # [1, T]
    room_for_output = args.max_len_cache - input_ids.shape[1] + 1   # the same rule LLMEngine.add_request uses
    if room_for_output < 1 or (args.max_tokens or 0) > room_for_output:
        parser.error(f"prompt ({input_ids.shape[1]} tokens) + --max-tokens does not fit --max-len-cache "
                     f"{args.max_len_cache}: at most {max(room_for_output, 0)} new tokens fit")
    eos = load_eos_ids()

    if use_cache:
        start = time.perf_counter()
        warm_up(input_ids[0].tolist(), weights, cfg)
        print(f"warm-up {time.perf_counter() - start:.1f} s (not counted below)")
    else:
        with torch.inference_mode():
            forward(input_ids, weights, cfg, logits_to_keep=1)

    if use_cache:
        cache = BlockPool.for_requests(cfg, num_requests=1, max_len_cache=args.max_len_cache)
        mode = "greedy" if params.is_greedy else (f"sampling: temperature {params.temperature}, "
                                                  f"top_p {params.top_p}, top_k {params.top_k}, seed {params.seed}")
        backend_name = make_attention_backend(settings.attention_backend, cfg, cache).name
        print(f"device: {describe_device(device)}, {settings.torch_dtype}, attention: {backend_name}")
        print(f"mode: KV cache ({cache.nbytes() / 1e6:.1f} MB), {mode}")
        stream = (t for _, t in generate_stream([input_ids[0].tolist()], params, weights, cfg, cache, eos))
    else:
        print("mode: no cache")
        stream = greedy_stream(input_ids, weights, cfg, args.max_tokens or room_for_output, eos)

    token_times, new_ids = [], []
    start = time.perf_counter()
    for token_id in stream:
        token_times.append(time.perf_counter())
        new_ids.append(token_id)
        print(tok.decode([token_id], skip_special_tokens=True), end="", flush=True)
    print()

    n = len(new_ids)
    print(f"prompt {input_ids.shape[1]} tokens, generated {n} tokens")
    print(f"TTFT {(token_times[0] - start) * 1000:.0f} ms")
    if n > 1:
        tpot = (token_times[-1] - token_times[0]) / (n - 1)
        print(f"TPOT {tpot * 1000:.0f} ms  ->  decode speed {1 / tpot:.2f} tokens/s")

if __name__ == "__main__":
    main()