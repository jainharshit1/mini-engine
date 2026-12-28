"""Offline benchmark on ShareGPT: how fast is an engine by itself (no server, no HTTP, no tokens-to-text)?

Runs the same public prompts through our engine or through vLLM, called directly from Python. Each engine needs
its own environment, so run it once in each, from the repo root:
    python scripts/bench_engine.py mini                      # our engine
    <vllm environment>/bin/python scripts/bench_engine.py vllm
Options:  --batch-sizes 1 8 32 64    --dataset <ShareGPT json>    --save (append the table to results.md)

How decode is separated from prefill: every batch runs twice, making 1 token and NUM_NEW_TOKENS tokens per request.
The first run is (almost) only prefill, so
    TPOT = (seconds for NUM_NEW_TOKENS - seconds for 1) / (NUM_NEW_TOKENS - 1)
EOS is ignored, so every request makes exactly that many tokens. Both engines get the same limits (below).
"""
import argparse, hashlib, json, random, statistics, sys, time
from functools import partial
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                       # vLLM's environment does not have our package installed
from engine.config import load_settings

# used only by this script (engine-wide settings live in config.env)
DEFAULT_DATASET = ROOT.parent / "mini-engine-files" / "data" / "ShareGPT_V3_unfiltered_cleaned_split.json"
RESULTS_FILE = ROOT / "results.md"
DEFAULT_BATCH_SIZES = [1, 8, 32, 64]
NUM_NEW_TOKENS = 256
NUM_REPEATS = 3                                     # the median of this many runs is reported
MIN_PROMPT_TOKENS, MAX_PROMPT_TOKENS = 4, 1024      # the limits vLLM's own ShareGPT benchmark uses
MAX_NUM_BATCHED_TOKENS = 2048                       # token budget of one step
VLLM_GPU_MEMORY_FRACTION = 0.6
SHUFFLE_SEED = 0


def load_sharegpt_prompts(num_prompts, dataset_file, tokenizer):
    """The first user message of num_prompts conversations, as the model expects it -> list of token-ID lists.
    The seed is fixed, so both engines get the same prompts."""
    conversations = [entry["conversations"] for entry in json.loads(Path(dataset_file).read_text(encoding="utf-8"))
                     if len(entry.get("conversations", [])) >= 2]
    random.Random(SHUFFLE_SEED).shuffle(conversations)
    prompts = []
    for conversation in conversations:
        text = tokenizer.apply_chat_template([{"role": "user", "content": conversation[0]["value"]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        prompt_token_ids = tokenizer.encode(text)
        if MIN_PROMPT_TOKENS <= len(prompt_token_ids) <= MAX_PROMPT_TOKENS:
            prompts.append(prompt_token_ids)
        if len(prompts) == num_prompts:
            return prompts
    raise ValueError(f"only {len(prompts)} usable prompts in {dataset_file}, {num_prompts} needed")


def load_mini_engine(settings, max_num_seqs):
    """Returns (description, engine)."""
    from engine.config import describe_device, set_torch_threads
    from engine.llm_engine import LLMEngine
    from engine.qwen3 import load_config, load_weights
    set_torch_threads(settings)
    engine = LLMEngine(load_weights(), load_config(), max_num_seqs=max_num_seqs, max_waiting=max_num_seqs,
                       max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
                       max_len_cache=MAX_PROMPT_TOKENS + NUM_NEW_TOKENS, enable_prefix_caching=False)
    recorded = lambda graphs: "off" if graphs is None else (f"{len(graphs.sizes)} sizes, recorded in "
                                                            f"{graphs.seconds_to_record:.1f} s")
    return (f"mini-engine, {describe_device(settings.torch_device)}, {settings.torch_dtype}, "
            f"attention: {engine.attention_backend.name}, merged jobs: {'off' if engine.merged_layer is None else 'on'}, "
            f"decode graph: {recorded(engine.decode_graphs)}, prefill graph: {recorded(engine.prefill_graphs)}, "
            f"prepare ahead: {'on' if engine.prepare_ahead else 'off'}"), engine


def run_mini_engine(engine, prompts, num_new_tokens):
    """Run all prompts together through our engine. Returns the seconds taken."""
    from engine.sampling_params import SamplingParams
    params = SamplingParams(temperature=0, max_tokens=num_new_tokens, ignore_eos=True)
    start = time.perf_counter()
    for i, prompt in enumerate(prompts):
        engine.add_request(f"request-{i}", prompt, params)
    num_output_tokens = 0
    while engine.has_unfinished_requests():
        num_output_tokens += len(engine.step())     # step() ends with the new tokens on the CPU, so the GPU is done
    seconds = time.perf_counter() - start
    assert num_output_tokens == len(prompts) * num_new_tokens
    return seconds


def load_vllm(settings, max_num_seqs):
    """Returns (description, engine). Same precision and limits as ours; everything else is vLLM's default."""
    import vllm
    dtype = str(settings.torch_dtype).removeprefix("torch.")
    llm = vllm.LLM(model=str(settings.model_dir), dtype=dtype, max_num_seqs=max_num_seqs,
                   max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS, max_model_len=MAX_PROMPT_TOKENS + NUM_NEW_TOKENS,
                   enable_prefix_caching=False, gpu_memory_utilization=VLLM_GPU_MEMORY_FRACTION)
    return f"vLLM {vllm.__version__}, {dtype}", llm


def run_vllm(llm, prompts, num_new_tokens):
    """Run all prompts together through vLLM. Returns the seconds taken."""
    from vllm import SamplingParams
    params = SamplingParams(temperature=0, max_tokens=num_new_tokens, ignore_eos=True, detokenize=False)
    start = time.perf_counter()
    answers = llm.generate([{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False)
    seconds = time.perf_counter() - start
    assert sum(len(answer.outputs[0].token_ids) for answer in answers) == len(prompts) * num_new_tokens
    return seconds


def measure_decode(run, prompts):
    """run(prompts, num_new_tokens) -> seconds. Returns the numbers of one batch size."""
    run(prompts, NUM_NEW_TOKENS)                    # warm-up, not measured
    prefill_s = statistics.median(run(prompts, 1) for _ in range(NUM_REPEATS))
    total_s = statistics.median(run(prompts, NUM_NEW_TOKENS) for _ in range(NUM_REPEATS))
    tpot_s = (total_s - prefill_s) / (NUM_NEW_TOKENS - 1)
    return {"batch": len(prompts), "prompt_tokens": sum(len(p) for p in prompts), "prefill_ms": prefill_s * 1000,
            "tpot_ms": tpot_s * 1000, "decode_tok_s": len(prompts) / tpot_s,
            "total_tok_s": len(prompts) * NUM_NEW_TOKENS / total_s}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["mini", "vllm"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    max_num_seqs = max(args.batch_sizes)
    prompts = load_sharegpt_prompts(max_num_seqs, args.dataset, AutoTokenizer.from_pretrained(str(settings.model_dir)))
    prompts_id = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()[:8]   # equal = both engines got the same prompts

    load, run = {"mini": (load_mini_engine, run_mini_engine), "vllm": (load_vllm, run_vllm)}[args.engine]
    description, engine = load(settings, max_num_seqs)
    title = f"{description}; ShareGPT prompts {prompts_id}, {NUM_NEW_TOKENS} new tokens, median of {NUM_REPEATS}"
    table = ["| Requests together | Prompt tokens (all) | Prefill (ms) | Decode: TPOT (ms) | Decode tok/s (all) | Total tok/s |",
             "|---|---|---|---|---|---|"]
    for batch_size in args.batch_sizes:
        m = measure_decode(partial(run, engine), prompts[:batch_size])
        table.append(f"| {m['batch']} | {m['prompt_tokens']} | {m['prefill_ms']:.1f} | {m['tpot_ms']:.2f} "
                     f"| {m['decode_tok_s']:.0f} | {m['total_tok_s']:.0f} |")
        print(f"{batch_size} requests: TPOT {m['tpot_ms']:.2f} ms, decode {m['decode_tok_s']:.0f} tok/s", flush=True)
    text = "\n".join(table)
    print(f"\n{title}\n\n{text}")
    if args.save:
        with open(RESULTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n\n## Engine alone, no server ({title})\n\n{text}\n")
        print(f"\nappended to {RESULTS_FILE.name}")


if __name__ == "__main__":                          # needed: vLLM starts a second process that imports this file
    main()
