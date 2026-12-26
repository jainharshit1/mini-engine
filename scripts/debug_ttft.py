"""Where does the time to first token go? Run from the repo root:
    python scripts/debug_ttft.py
Prints: load time, the reference warm-up, the import of the engine modules, a breakdown of
the first (prefill) step three times in a row, and the full TTFT three times in a row.
If run 1 is much slower than runs 2 and 3, the difference is one-time start-up cost."""
import time, torch
from transformers import AutoTokenizer
from engine.config import load_settings, set_torch_threads
from engine.qwen3 import load_config, load_weights, load_eos_ids, forward, forward_batch
from engine.kv_cache import BlockPool
from engine.sampling_params import SamplingParams

# used only by this script (engine-wide settings live in config.env)
QUESTION = "what is GPU?"
NEW_TOKENS_PREFILL_RUN = 64        # max_tokens of the request whose first step is timed part by part
NEW_TOKENS_STREAM_RUN = 8          # max_tokens of the generate_stream run (only the first token is timed)
NUM_RUNS = 3                       # run 1 includes one-time start-up costs; runs 2+ show the steady state
settings = load_settings()
set_torch_threads(settings)


def now():
    """The time after all launched GPU work is done (a launch returns before the GPU has finished)."""
    if settings.torch_device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def ms(seconds):
    return f"{seconds * 1000:7.1f} ms"


start = now()
cfg, weights = load_config(), load_weights()
print(f"load weights               {ms(now() - start)}")
tok = AutoTokenizer.from_pretrained(str(settings.model_dir))
text = tok.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
prompt = tok.encode(text)
eos = load_eos_ids()
print(f"CPU threads used by torch: {torch.get_num_threads()},  prompt tokens: {len(prompt)}")

with torch.inference_mode():
    start = now()
    forward(torch.tensor([prompt], device=settings.torch_device), weights, cfg, logits_to_keep=1)      # the warm-up generate.py does
    print(f"reference warm-up          {ms(now() - start)}")

start = now()
from engine.llm_engine import LLMEngine                                  # modules the engine path adds
from engine.sampler import sample
from engine.qwen3 import generate_stream
print(f"import engine modules      {ms(now() - start)}")


def prefill_step_breakdown(run):
    """Run only the first (prefill) step by hand and time each part."""
    cache = BlockPool.for_requests(cfg, num_requests=1, max_len_cache=len(prompt) + NEW_TOKENS_PREFILL_RUN)
    engine = LLMEngine(weights, cfg, eos_token_ids=eos, max_num_seqs=1,
                       max_num_batched_tokens=len(prompt), cache=cache)
    engine.add_request(0, prompt, SamplingParams(temperature=0, max_tokens=NEW_TOKENS_PREFILL_RUN))
    times = {}
    with torch.inference_mode():
        t = now(); engine.scheduler.schedule();                       times["schedule"] = now() - t
        t = now(); step = engine.batch.prepare();                     times["prepare"] = now() - t
        t = now(); logits = forward_batch(step, weights, cfg, cache, engine.attention_backend); times["forward_batch"] = now() - t
        R = engine.batch.num_reqs
        t = now()
        sample(logits, engine.batch.temperature[:R], engine.batch.top_k[:R],
               engine.batch.top_p[:R], engine.batch.generator[:R])
        times["sample"] = now() - t
    engine.abort_request(0)                                              # give the blocks back
    print(f"prefill step, run {run}:   " + "  ".join(f"{k} {ms(v)}" for k, v in times.items()))


for run in range(1, NUM_RUNS + 1):
    prefill_step_breakdown(run)

for run in range(1, NUM_RUNS + 1):
    cache = BlockPool.for_requests(cfg, num_requests=1, max_len_cache=len(prompt) + NEW_TOKENS_STREAM_RUN)
    start = now()
    stream = generate_stream([prompt], SamplingParams(temperature=0, max_tokens=NEW_TOKENS_STREAM_RUN),
                             weights, cfg, cache, eos)
    next(stream)
    print(f"full TTFT (generate_stream), run {run}: {ms(now() - start)}")
    stream.close()
