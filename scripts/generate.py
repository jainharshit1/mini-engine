import sys, time, torch
from transformers import AutoTokenizer
from engine.qwen3 import (load_config, load_weights, rms_norm, ROOT,
                          embed, rope_cos_sin, apply_rope, attention,
                          mlp, decoder_layer, forward, greedy_generate,
                          ScheduledSeq, forward_step, generate_cached, load_eos_ids, greedy_stream, greedy_stream_batch)
from engine.kv_cache import KVCache

MAX_NEW = 64
MODEL_DIR = ROOT / "Qwen3-0.6B"
def main():
    args = sys.argv[1:]
    use_cache = "--no-cache" not in args
    question = " ".join(a for a in args if a != "--no-cache") or "What is the capital of France?"

    cfg, weights = load_config(), load_weights()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))           # text <-> IDs only
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    input_ids = torch.tensor([tok.encode(text)])                   # [1, T]
    eos = load_eos_ids()

    with torch.inference_mode():
        forward(input_ids, weights, cfg, logits_to_keep=1)         # warm-up

    if use_cache:
        cache = KVCache(cfg, num_slots=1, max_len=input_ids.shape[1] + MAX_NEW)
        print(f"mode: KV cache ({cache.nbytes() / 1e6:.1f} MB)")
        stream = (t for _, t in greedy_stream_batch([input_ids[0].tolist()], weights, cfg,
                                                     cache, MAX_NEW, eos))
    else:
        print("mode: no cache")
        stream = greedy_stream(input_ids, weights, cfg, MAX_NEW, eos)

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